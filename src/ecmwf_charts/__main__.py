import sys

from ecmwf_charts import app


def main():
    match sys.argv[1:]:
        case ["rebuild"]:
            app.rebuild()
        case _:
            import asyncio
            asyncio.run(app.main())


main()
