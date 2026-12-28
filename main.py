import os
import urllib.parse
import xml.etree.ElementTree as ET
import requests
import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

st.set_page_config(page_title="City Assistant", page_icon="🌤️", layout="centered")
st.title("🌤️ City & General Assistant")
st.caption("Ask anything—uses live tools only for city weather and news.")

# 1. Weather Tool (Open-Meteo)
@tool
def get_weather(city: str) -> str:
    """Get the current weather conditions and temperature for a given city."""
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"
    geo_res = requests.get(geo_url, params={"name": city, "count": 1}, timeout=10).json()

    if not geo_res.get("results"):
        return f"Could not find coordinates for '{city}'."

    location = geo_res["results"][0]
    lat, lon = location["latitude"], location["longitude"]
    resolved_name = f"{location['name']}, {location.get('country', '')}"

    weather_url = "https://api.open-meteo.com/v1/forecast"
    weather_params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,weather_code",
        "timezone": "auto",
    }
    weather_res = requests.get(weather_url, params=weather_params, timeout=10).json()
    current = weather_res.get("current", {})

    if not current:
        return f"No weather data found for {resolved_name}."

    return (
        f"Location: {resolved_name}\n"
        f"Temperature: {current['temperature_2m']}°C\n"
        f"Feels Like: {current['apparent_temperature']}°C\n"
        f"Humidity: {current['relative_humidity_2m']}%\n"
        f"Wind Speed: {current['wind_speed_10m']} km/h\n"
        f"WMO Weather Code: {current['weather_code']}"
    )


# 2. City News Tool (Google News RSS)
@tool
def get_city_news(city: str) -> str:
    """Get the latest top 5 news headlines for a given city."""
    encoded_city = urllib.parse.quote(f"{city} news")
    url = f"https://news.google.com/rss/search?q={encoded_city}&hl=en-IN&gl=IN&ceid=IN:en"

    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        res.raise_for_status()

        root = ET.fromstring(res.content)
        items = root.findall(".//item")[:5]

        if not items:
            return f"No recent news found for '{city}'."

        headlines = [
            item.find("title").text
            for item in items
            if item.find("title") is not None
        ]
        return f"Latest news for {city}:\n" + "\n".join(f"- {h}" for h in headlines)

    except Exception as e:
        return f"Error fetching news for '{city}': {e}"


# 3. Cache Agent & Memory so they persist across Streamlit reruns
@st.cache_resource
def load_agent():
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    memory = MemorySaver()
    return create_agent(
        model=llm,
        tools=[get_weather, get_city_news],
        checkpointer=memory,
        system_prompt=(
            "You are a helpful general-purpose assistant. "
            "You can answer any question directly using your own knowledge. "
            "ONLY call a tool when the user specifically asks for:\n"
            "- Current weather or temperature of a city -> use get_weather "
            "(translate numeric WMO weather codes into plain-English conditions like clear sky, partly cloudy, or rain).\n"
            "- Latest news for a city -> use get_city_news. "
            "When listing news, output ONLY a numbered list of the top 5 news items as very short "
            "3 to 5 word topics (example format:\n1. IT jobs in Indore\n2. Drought in Indore).\n\n"
            "For all other questions (general knowledge, coding, casual chat, etc.), "
            "DO NOT use any tools—just answer normally."
        ),
    )


agent = load_agent()

# 4. Manage chat history & thread ID in session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "chat_1"

# Sidebar button to clear chat memory
with st.sidebar:
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = f"chat_{len(st.session_state.thread_id) + 1}"
        st.rerun()

# Render existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if user_input := st.chat_input("Ask about weather, city news, or anything else..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            result = agent.invoke(
                {"messages": [("human", user_input)]},
                config=config,
            )

            content = result["messages"][-1].content
            if isinstance(content, list):
                text = "".join(
                    block.get("text", "") for block in content if isinstance(block, dict)
                )
            else:
                text = content

            st.markdown(text)

    st.session_state.messages.append({"role": "assistant", "content": text})