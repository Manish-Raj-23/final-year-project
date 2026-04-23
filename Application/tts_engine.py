import pyttsx3
import threading
import time

# --- CONFIGURATION ---
COOLDOWN_SECONDS = 4
last_spoken = {}
speech_lock = threading.Lock()

def setup_voice_engine():
    """Initializes the TTS engine with preferred properties."""
    engine = pyttsx3.init()
    voices = engine.getProperty('voices')
    try:
        # Index 1 is usually a female voice on Windows, 0 is male.
        # If it fails, it defaults to the system default.
        engine.setProperty('voice', voices[1].id)
    except:
        pass
    
    engine.setProperty('rate', 160) # Speed of speech
    return engine

def speak_thread(text):
    """
    The actual function that runs in a separate thread.
    We create a NEW engine instance inside the thread to avoid 
    conflicts with the main thread's loop.
    """
    with speech_lock:
        try:
            local_engine = setup_voice_engine()
            local_engine.say(text)
            local_engine.runAndWait()
        except Exception as e:
            print(f"[TTS Error] {e}")

def speak(text):
    """
    Public function to be called from the main app.
    Starts the speech in a non-blocking background thread.
    """
    threading.Thread(target=speak_thread, args=(text,), daemon=True).start()

def smart_warning(track_id, class_name, message):
    """
    Handles logic: Checks cooldowns before speaking.
    returns: True if it spoke, False if on cooldown.
    """
    current_time = time.time()
    
    # Create a unique key for this specific object ID
    # e.g. "pothole_45" or "car_1"
    unique_key = f"{class_name}_{track_id}"
    
    if current_time - last_spoken.get(unique_key, 0) > COOLDOWN_SECONDS:
        full_text = f"{class_name} {message}"
        print(f"[VOICE] {full_text}")
        speak(full_text)
        last_spoken[unique_key] = current_time
        return True
    
    return False

# --- TEST BLOCK ---
# This only runs if you run this file directly (not when imported)
if __name__ == "__main__":
    print("Testing TTS Module...")
    speak("System Online. Voice check complete.")
    time.sleep(4) # Keep script alive long enough to hear audio