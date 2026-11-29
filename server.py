from pathlib import Path
from flask import Flask, send_from_directory

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder="dashboard", static_url_path="")

@app.get("/manus-routes.json")
def routes():
    return send_from_directory(ROOT / "public", "manus-routes.json")

@app.get("/results/<path:filename>")
def results(filename):
    return send_from_directory(ROOT / "results", filename)

@app.get("/")
def index():
    return send_from_directory(ROOT / "dashboard", "index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3000, debug=False)
