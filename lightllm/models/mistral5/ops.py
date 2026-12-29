import torch
from torch import Tensor
import torch.nn.functional as F


def unpack_mxfp4(packed: Tensor, scales: Tensor) -> Tensor:
    """Two low-nibble-first E2M1 values per byte and one E8M0 scale per group of 32."""
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=packed.device)
    blocks = lut[codes.long()].unflatten(-1, (-1, 32))
    return torch.ldexp(blocks, scales.int().unsqueeze(-1) - 127).flatten(-2).bfloat16()


def mxfp8(x: Tensor, scale: Tensor | None = None) -> Tensor:
    """Round groups of 32 to E4M3 with power-of-two scales, then run BF16 GEMMs."""
    blocks = x.float().unflatten(-1, (-1, 32))
    if scale is None:
        peak = blocks.abs().amax(dim=-1) / 448.0
        scale = peak.log2().ceil().clamp(min=-126, max=127).exp2()
    scale = scale.unsqueeze(-1)
    rounded = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (rounded.float() * scale).flatten(-2).to(x.dtype)


def project(x: Tensor, w: dict, name: str) -> Tensor:
    if name + ".qscale_weight" in w:
        x = mxfp8(x=x)
    return F.linear(x, w[name + ".weight"])


def read(streams: Tensor, logits: Tensor, weight: Tensor, eps: float) -> Tensor:
    hidden = logits.float().sigmoid().to(streams.dtype).float() @ streams.float()
    return F.rms_norm(hidden, (hidden.size(-1),), weight=weight.float(), eps=eps).to(weight.dtype)


def write(streams: Tensor, delta: Tensor, w: dict, prefix: str, forget: float) -> Tensor:
    write_gate = 2 * w[prefix + ".writer.write_logit"].float().sigmoid()
    retention = 1 - forget * torch.sigmoid(-w[prefix + ".writer.discount.retention_logit"].float())
    return (streams.float() * retention[:, None] + delta[:, None, :].float() * write_gate[:, None]).to(streams.dtype)


def activation(x: Tensor, clamp: float) -> Tensor:
    return ((x.float() / clamp).tanh().relu() * clamp).square().to(x.dtype)


def feedforward(x: Tensor, w: dict, prefix: str, clamp: float) -> Tensor:
    hidden = project(x=x, w=w, name=prefix + ".w1")
    hidden = activation(x=hidden, clamp=clamp)
    return project(x=hidden, w=w, name=prefix + ".w2")


def routed(x: Tensor, w: dict, params: dict) -> Tensor:
    cfg = params["moe"]
    scores = F.linear(x.float(), w["gate.weight"].float()).sigmoid()
    choice = (scores + w["router_biases"].float()).topk(cfg["num_experts_per_tok"], dim=-1).indices
    prob = scores.gather(dim=-1, index=choice)
    prob = prob / prob.sum(dim=-1, keepdim=True) * cfg["routed_scale"]
    latent = F.linear(x, w["routed_expert_down_proj.weight"])
    result = torch.zeros_like(latent, dtype=torch.float32)
    for expert in choice.unique().tolist():
        rows, slots = torch.where(choice == expert)
        base = f"experts.{expert}."
        up = unpack_mxfp4(packed=w[base + "w1.weight"], scales=w[base + "w1.weight_scale"])
        h = F.linear(latent[rows], up)
        h = activation(x=h, clamp=params["squared_relu_tanh_clamp_scale"])
        down = unpack_mxfp4(packed=w[base + "w2.weight"], scales=w[base + "w2.weight_scale"])
        h = F.linear(h, down)
        result.index_add_(0, rows, h.float() * prob[rows, slots, None])
    result = F.rms_norm(
        result, (result.size(-1),), weight=w["routed_expert_norm.weight"].float(), eps=params["norm_eps"]
    )
    return F.linear(result.to(x.dtype), w["routed_expert_up_proj.weight"])


def delta_product(x: Tensor, w: dict, params: dict, history: dict) -> Tensor:
    cfg = params["gdp"]
    heads, step = cfg["n_v_heads"], cfg["num_householder"]
    width = cfg["conv_kernel_size"] - 1
    signals = []
    for name in "qkv":
        projected = F.linear(x, w[f"attention.w{name}.weight"])
        tail = history.get(name)
        if tail is None:
            tail = projected.new_zeros((width, projected.size(-1)))
        data = torch.cat((tail, projected))
        history[name] = data[-width:].clone()
        kernel = w[f"attention.{name}_conv1d.weight"]
        signal = (data.unfold(0, width + 1, 1).float() * kernel.float()).sum(dim=-1)
        signals.append(F.silu(signal).to(x.dtype).float())
    q, k, v = signals
    q = F.normalize(q.view(len(x), heads, -1), dim=-1)
    k = F.normalize(k.view(len(x), heads, step, -1), dim=-1)
    v = v.view(len(x), heads, step, -1)
    decay = F.linear(x, w["attention.w_decay.weight"]).float()
    decay = -w["attention.decay.A_log"].float().exp() * F.softplus(decay + w["attention.decay.dt_bias"].float())
    beta = F.linear(x, w["attention.w_beta.weight"]).float().sigmoid().view(len(x), heads, step)
    state = history.get("state")
    if state is None:
        state = q.new_zeros(heads, q.size(-1), v.size(-1))
    rows = []
    for t in range(len(x)):
        state = state * decay[t, :, None, None].exp()
        for i in range(step):
            key = k[t, :, i]
            delta = v[t, :, i] - (key[:, :, None] * state).sum(dim=1)
            state = state + beta[t, :, i, None, None] * key[:, :, None] * delta[:, None, :]
        rows.append((q[t, :, :, None] * state).sum(dim=1) * q.size(-1) ** -0.5)
    history["state"] = state
    gate = F.linear(x, w["attention.wo_gate.weight"])
    mixed = torch.stack(rows) * F.silu(gate.float()).view(len(x), heads, -1)
    mixed = F.rms_norm(mixed, (mixed.size(-1),), eps=params["norm_eps"])
    mixed = mixed.flatten(1) * w["attention.o_norm.weight"].float()
    return F.linear(mixed.to(x.dtype), w["attention.wo.weight"])
