# backend/test_assemblyai_key.py
import asyncio
import os
from dotenv import load_dotenv
import assemblyai as aai

# --- Setup ---
load_dotenv()
API_KEY = os.getenv("ASSEMBLYAI_API_KEY")

if not API_KEY:
    print("❌ ERROR: ASSEMBLYAI_API_KEY not found in .env file.")
    exit()

print("Key Loaded. Attempting to connect to AssemblyAI...")
aai.settings.api_key = API_KEY

# --- Synchronous Placeholder Functions ---
def on_data(transcript: aai.RealtimeTranscript):
    pass # We don't need to do anything with data for this test

def on_error(error: aai.RealtimeError):
    # This function will now correctly print the real error from AssemblyAI
    print("\n" + "="*50)
    print(f"❌ FAILURE: The connection was rejected by AssemblyAI.")
    print(f"Error Details From Server: {error}")
    print("="*50 + "\n")

# --- The Test ---
async def main():
    try:
        transcriber = aai.RealtimeTranscriber(
            on_data=on_data,
            on_error=on_error, # This will now be called correctly
            sample_rate=44_100
        )
        
        await transcriber.connect()
        
        # Keep the connection open for a moment to see if an error occurs
        await asyncio.sleep(2)

        print("\n" + "="*50)
        print("✅ SUCCESS: The connection was accepted. Your API key is VALID.")
        print("="*50 + "\n")

        await transcriber.close()

    except Exception as e:
        # This will catch other errors, like the original 403 if it happens at connect time
        print("\n" + "="*50)
        print(f"❌ FAILURE: The connection failed before it could be established.")
        print(f"Error Details: {e}")
        print("="*50 + "\n")

if __name__ == "__main__":
    asyncio.run(main())