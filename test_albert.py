
import os
import requests
from dotenv import load_dotenv

from aqtp.occupancy_data import (
    load_occupancy_data,
    observation_to_prompt,
)

load_dotenv()

api_key = os.getenv("ALBERT_API_KEY")

if not api_key:
    raise RuntimeError("ALBERT_API_KEY is missing from .env")

base_url = "https://albert.api.etalab.gouv.fr"

headers = {
    "Authorization": f"Bearer {api_key}",
}

# Discover models available to your account.
response = requests.get(
    f"{base_url}/v1/models",
    headers=headers,
    timeout=30,
)
response.raise_for_status()

models = response.json().get("data", [])

print("Available models:")
for model in models:
    print("-", model.get("id"))

# Set this after inspecting the available model IDs.
model_id = os.getenv("ALBERT_MODEL")

if not model_id:
    print(
        "\nAdd ALBERT_MODEL=<model-id> to your .env "
        "and run this script again."
    )
    raise SystemExit(0)

# Read one real sensor observation.
df = load_occupancy_data()
row = df.iloc[0]

prompt = observation_to_prompt(row)

payload = {
    "model": model_id,
    "messages": [
        {
            "role": "system",
            "content": (
                "You estimate smart-room occupancy. "
                "Respond with only one integer: 0, 1, 2, or 3."
            ),
        },
        {
            "role": "user",
            "content": prompt,
        },
    ],
    "temperature": 0,
    "max_completion_tokens": 32,
}

response = requests.post(
    f"{base_url}/v1/chat/completions",
    headers=headers,
    json=payload,
    timeout=90,
)
response.raise_for_status()

result = response.json()
prediction = result["choices"][0]["message"]["content"]

print("\nAlbert prediction:", prediction)
print("Ground truth:", int(row["Room_Occupancy_Count"]))

try:
    predicted_count = int(prediction.strip())
    print(
        "Correct:",
        predicted_count == int(row["Room_Occupancy_Count"]),
    )
except (ValueError, AttributeError):
    print("Invalid prediction format")
