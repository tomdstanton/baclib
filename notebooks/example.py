import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])

with app.setup:
    from os import getenv

    from baclib.client.pathogenwatch import PathogenwatchClient


@app.cell
def _():
    pw = PathogenwatchClient(getenv("PW_API_KEY"))
    pw_collections = pw.get_collections()
    pw_collections


if __name__ == "__main__":
    app.run()
