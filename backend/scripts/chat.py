import argparse
from pathlib import Path
from deerflow.config.app_config import AppConfig
from deerflow.models.factory import create_chat_model
from dotenv import load_dotenv
def main(argv:list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="通过自己的配置和工厂调用真实模型")
    parser.add_argument("--config",type=Path,default=Path("../config.yaml"),help="配置文件路径,默认从backend目录读取../config.yaml",)
    parser.add_argument("--model",type=str,default=None,help="配置中的name;忽略时使用第一个模型配置")
    parser.add_argument("--prompt",type=str,required=True,help="发送给模型的问题")
    args = parser.parse_args(argv)
    env_path = Path(__file__).resolve().parents[2] / ".env"
    load_dotenv(
        dotenv_path=env_path,
        override=False,
        encoding="utf-8",
    )
    config = AppConfig.from_file(args.config)
    model = create_chat_model(args.model,app_config=config)
    reply = model.invoke([('human',args.prompt)])
    print(type(reply).__name__)
    print(reply.content)


if __name__ == "__main__":
    main()