import requests

class FSClient:
    def __init__(self):
        self.base_url = 'http://xxx'


    def post(self, path: str='', token: str='', json=None):


        headers = {
            "Authorization": f"Bearer {token}"
        }
        url = self.base_url + path
        res = requests.post(url, json=json, headers=headers)

        if res.status_code != 200:
            raise Exception(f"HTTP {res.status_code}: {res.text}")

        data = res.json()
        if isinstance(data, dict) and data.get("hasError"):
            raise Exception(data["message"])

        return data

    def upload(self, path: str='', files=None, data=None, token: str=''):

        headers = {
            "Authorization": f"Bearer {token}"
        }
        url = self.base_url + path
        res = requests.post(
            url,
            files=files,
            data=data,
            headers=headers
        )
        if res.status_code != 200:
            raise Exception(res.text)
        return res.text