"""Pinned public dense embedding/rerank assets; no runtime manifest trust.

Small files verified with Git blob SHA1 then SHA256; weights use official LFS SHA256.
Sources: https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true
Only the dense BGE-M3 files are supported.
"""

RETRIEVAL_ASSETS = {
    "bge-m3": {
        "repo": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "files": {
            "pytorch_model.bin": (
                2271145830,
                "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38",
            ),
            "config.json": (
                687,
                "26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa",
            ),
            "modules.json": (
                349,
                "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
            ),
            "config_sentence_transformers.json": (
                123,
                "1eef72430e7194a1e59680e635aed81ffa083f05668dbc5bb1c56c04c0999c38",
            ),
            "sentence_bert_config.json": (
                54,
                "eb9b44b13c0f52a3b3685c3b1cbdea1ba8b04bea123b98f61610048940776eb1",
            ),
            "1_Pooling/config.json": (
                191,
                "e54c164a07274f2eb45bb724f54a79d1efcc90c41573887cd9a29aeee0597352",
            ),
            "tokenizer.json": (
                17098108,
                "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08",
            ),
            "tokenizer_config.json": (
                444,
                "a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4",
            ),
            "special_tokens_map.json": (
                964,
                "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835",
            ),
            "sentencepiece.bpe.model": (
                5069051,
                "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
            ),
        },
    },
    "qwen3-embedding-0.6b": {
        "repo": "Qwen/Qwen3-Embedding-0.6B",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "files": {
            "model.safetensors": (
                1191586416,
                "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
            ),
            "config.json": (
                727,
                "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
            ),
            "modules.json": (
                349,
                "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
            ),
            "config_sentence_transformers.json": (
                215,
                "10667c72ddb772627bf1780cb7f86af8e2ae0032b8c243c731172064105c6961",
            ),
            "1_Pooling/config.json": (
                313,
                "37bf193fa101f19101bfad9c31d3eb0f786e247b7b1e5cb7f007d730eed1ddbd",
            ),
            "tokenizer.json": (
                11423705,
                "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
            ),
            "tokenizer_config.json": (
                9706,
                "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
            ),
            "merges.txt": (
                1671853,
                "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
            ),
            "vocab.json": (
                2776833,
                "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
            ),
        },
    },
    "qwen3-reranker-0.6b": {
        "repo": "Qwen/Qwen3-Reranker-0.6B",
        "revision": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
        "files": {
            "model.safetensors": (
                1191588280,
                "27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b",
            ),
            "config.json": (
                727,
                "d479c427a9ca5295218063d4f9aca4f297ab4ac27487cca7af42c84643d51ef0",
            ),
            "tokenizer.json": (
                11422654,
                "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
            ),
            "tokenizer_config.json": (
                9706,
                "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
            ),
            "merges.txt": (
                1671853,
                "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
            ),
            "vocab.json": (
                2776833,
                "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
            ),
            "generation_config.json": (
                214,
                "81051cd3f6e77013827148d0b8a6ead93f8ac390d5ab805f849199f0af6a08db",
            ),
            "modules.json": (
                280,
                "6f13b6b4a89e577b591b2077bca40c67c26541a6740a8809267cb474f90806a9",
            ),
            "sentence_bert_config.json": (
                362,
                "3234ebd224d492cbe8d55d5ec80a3f408451c4db3005bafb64fe1c51c763e01e",
            ),
            "config_sentence_transformers.json": (
                325,
                "6a153d6696f78fd588c1c728967f0b773ea869d3c6028f151ce71ebe49140762",
            ),
            "1_LogitScore/config.json": (
                57,
                "73e3156450564d8a98b7e47bcf5aace0f29600828b51937da545571e84db3ff3",
            ),
            "chat_template.jinja": (
                741,
                "6f682162495ec5b39fd9005c01b6aa2a74669379fe967039f1e2cbbe8752369d",
            ),
        },
    },
}
