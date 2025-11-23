# app/routes/homepage.py

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <body style='background:#fafafa; text-align:center'>

        <h1>🧠 CIFAR-10 Generation API</h1>
        <p>Select a model below:</p>

        <button onclick="generate('ebm')">⚡ Generate with EBM</button>
        <button onclick="generate('diffusion')">🌫️ Generate with Diffusion</button>

        <div id="out"></div>

        <script>
            async function generate(model){
                document.getElementById("out").innerHTML="Generating...";
                const res = await fetch(`/generate/${model}`);
                const blob = await res.blob();
                const url = URL.createObjectURL(blob);

                document.getElementById("out").innerHTML =
                    `<img src='${url}' style='width:350px; margin-top:20px;'>`;
            }
        </script>

    </body>
    </html>
    """
