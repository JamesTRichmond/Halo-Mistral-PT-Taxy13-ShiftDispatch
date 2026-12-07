"""Download the pinned H200 snapshot in an image layer independent of the launcher."""

import sys


def main(model_id, revision, destination):
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    snapshot_download(
        model_id,
        revision=revision,
        local_dir=destination,
        token=False,
        # The Hub revision also ships a second, native Mistral checkpoint.
        allow_patterns=[
            "model*.safetensors",
            "model.safetensors.index.json",
            "config.json",
            "generation_config.json",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
        ],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
