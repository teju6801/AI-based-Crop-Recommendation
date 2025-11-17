import requests

API_KEY = "bc9d6746ce24b42dbf5e144cb0fbf01b"

def get_weather(lat: float, lon: float):
    url = f"http://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={API_KEY}&units=metric"
    r = requests.get(url)
    if r.status_code != 200:
        raise Exception(f"Weather API error: {r.text}")
    data = r.json()
    return {
        "temperature": data["main"]["temp"],
        "humidity": data["main"]["humidity"],
        "weather": data["weather"][0]["description"]
    }
