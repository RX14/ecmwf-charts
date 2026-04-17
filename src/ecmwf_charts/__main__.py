import sys

from ecmwf_charts import app, cli


def main():
    match sys.argv[1:]:
        case ["rebuild"]:
            app._run_cli(cli.rebuild)
        case ["validate"]:
            app._run_cli(cli.validate)
        case ["validate", "--fix"]:
            app._run_cli(lambda store: cli.validate(store, fix=True))
        case ["migrate"]:
            app._run_cli(cli.migrate)
        case _:
            import asyncio
            asyncio.run(app.main())


main()
