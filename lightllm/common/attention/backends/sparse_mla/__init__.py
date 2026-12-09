"""稀疏 MLA。带旋转通道和不带旋转通道各是一个子包。

rope 是 DeepSeek V3.2：query 带旋转通道，cache 是 bf16 或 fp8_ds_mla。
nope 是 GLM-5：没有旋转通道，cache 是 bf16 或 fp8_group64_e8m0。
两边的命令行 family 名都是 sparse_mla。
"""
