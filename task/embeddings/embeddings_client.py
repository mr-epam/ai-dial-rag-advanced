import requests

DIAL_EMBEDDINGS = 'https://ai-proxy.lab.epam.com/openai/deployments/{model}/embeddings'


class DialEmbeddingsClient:

    def __init__(self, deployment_name: str, api_key: str):
        if not api_key or not api_key.strip():
            raise ValueError("API key cannot be null or empty")

        self.deployment_name = deployment_name
        self.api_key = api_key

    def get_embeddings(self, input_list: list[str], dimensions: int) -> dict[int, list[float]]:
        url = DIAL_EMBEDDINGS.format(model=self.deployment_name)
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json'
        }
        payload = {
            'input': input_list,
            'dimensions': dimensions
        }
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        return {item['index']: item['embedding'] for item in data['data']}
