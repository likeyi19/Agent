"""Start the shared research UI on the loopback interface."""
import argparse

from storage.config import DEFAULT_CONFIG, load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    serve(args.config, args.port)


def serve(path, port):
    import uvicorn
    from .app import create_app

    config = load_config(path)
    uvicorn.run(create_app(config), host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
