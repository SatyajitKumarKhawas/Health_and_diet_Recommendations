import speech_recognition as sr

def recognize_speech_from_mic():
    recognizer = sr.Recognizer()

    try:
        with sr.Microphone() as source:
            print("🎙️ Adjusting for ambient noise... please wait.")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            print("🎤 Speak now...")

            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
            print("✅ Got your audio! Processing...")

        # Try Google Web Speech API
        try:
            text = recognizer.recognize_google(audio)
            print(f"📝 You said: {text}")
            return text

        except sr.UnknownValueError:
            print("❌ Could not understand the audio.")
            return None

        except sr.RequestError as e:
            print(f"⚠️ API request error: {e}")
            return None

    except sr.WaitTimeoutError:
        print("⏳ Listening timed out while waiting for speech.")
        return None

    except OSError:
        print("⚠️ No microphone found. Please check your device settings.")
        return None


if __name__ == "__main__":
    result = recognize_speech_from_mic()
    if result:
        # Here you can send `result` to your AI doctor model
        print(f"💡 Passing '{result}' to AI Doctor for processing...")
