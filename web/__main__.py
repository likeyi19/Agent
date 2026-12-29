"""Start the private, single-user research workspace."""
import argparse

from storage.config import DEFAULT_CONFIG, load_config


def main():
    import uvicorn
    from .app import create_app

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    config = load_config(args.config)
    uvicorn.run(create_app(config), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
