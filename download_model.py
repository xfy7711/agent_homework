from modelscope import snapshot_download


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CACHE_DIR = "/root/autodl-tmp/models"


def main() -> None:
    model_dir = snapshot_download(MODEL_ID, cache_dir=CACHE_DIR)
    print("模型下载完成：", model_dir)
    print("后续可以把这个路径设置为 MODEL_PATH。")


if __name__ == "__main__":
    main()

