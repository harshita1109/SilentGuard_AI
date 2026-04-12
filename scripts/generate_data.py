import json
import random
from datetime import datetime

normal_outputs = [
    "AI stands for Artificial Intelligence",
    "Machine learning is a subset of AI",
    "Deep learning uses neural networks",
]

abnormal_outputs = [
    "AI is a fruit",
    "Machine learning is cooking",
    "Neural networks are vegetables",
]


def generate_data(n=50):
    data = []

    for _ in range(n):
        is_anomaly = random.choice([0, 1])

        output = (
            random.choice(normal_outputs) if is_anomaly == 0 else random.choice(abnormal_outputs)
        )

        record = {
            "input": "What is AI?",
            "output": output,
            "timestamp": datetime.utcnow().isoformat(),
            "label": is_anomaly,
        }

        data.append(record)

    return data


if __name__ == "__main__":
    dataset = generate_data(100)

    with open("data/raw/logs.json", "w") as f:
        json.dump(dataset, f, indent=2)

    print("Dataset generated!")
