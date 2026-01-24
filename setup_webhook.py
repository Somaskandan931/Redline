#!/usr/bin/env python
"""
Redline Health Bot - Webhook Setup Script
Run this after starting ngrok
"""

import os
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

if not BOT_TOKEN:
    print("❌ Error: TELEGRAM_BOT_TOKEN not set in .env file")
    exit(1)

print("🤖 Redline Health Bot - Webhook Setup")
print("=" * 50)
print()

# Get ngrok URL from user
ngrok_url = input("📝 Enter your ngrok HTTPS URL: ").strip()

if not ngrok_url.startswith("https://"):
    print("❌ Error: URL must start with https://")
    exit(1)

# Remove trailing slash if present
ngrok_url = ngrok_url.rstrip("/")

print()
print("🔍 Step 1: Checking current webhook...")
response = requests.get(f"https://api.telegram.org/bot{BOT_TOKEN}/getWebhookInfo")
print(response.json())
print()

print("🗑️  Step 2: Deleting old webhook...")
response = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/deleteWebhook")
print(response.json())
print()

print(f"📌 Step 3: Setting new webhook to {ngrok_url}/webhook...")
response = requests.post(
    f"https://api.telegram.org/bot{BOT_TOKEN}/setWebhook",
    json={"url": f"{ngrok_url}/webhook"}
)
result = response.json()
print(result)
print()

if result.get("ok"):
    print("✅ Webhook set successfully!")
else:
    print("❌ Failed to set webhook. Check the error above.")
    exit(1)

print()
print("🔍 Step 4: Verifying webhook...")
response = requests.get(f"https://api.telegram.org/bot{BOT_TOKEN}/getWebhookInfo")
webhook_info = response.json()
print(webhook_info)
print()

# Verify the webhook URL
webhook_url = webhook_info.get("result", {}).get("url", "")
if webhook_url == f"{ngrok_url}/webhook":
    print("=" * 50)
    print("✅ Setup complete!")
    print("📱 Now test your bot on Telegram by sending /start")
    print("📊 Monitor logs in your backend terminal")
    print("=" * 50)
else:
    print(f"⚠️  Warning: Webhook URL mismatch!")
    print(f"   Expected: {ngrok_url}/webhook")
    print(f"   Got: {webhook_url}")