def main() -> int:
    try:
        from program.main import main as run_app
        run_app()
    except ModuleNotFoundError as exc:
        print(f"Missing dependency: {exc.name}")
        print("Install dependencies first: pip install -r requirements.txt")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
