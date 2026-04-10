import os
import asyncio
import traceback
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import json
from openai import OpenAI
from collections import deque
import time
import wave
import requests
from threading import Thread
import tempfile
import re
from datetime import datetime

# Load environment variables
load_dotenv()

# --- Configuration ---
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
ASSEMBLYAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY")

nvidia_client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY
)

# --- FastAPI App Setup ---
app = FastAPI(title="Speech Meet API", version="1.0.0")

# Updated CORS for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173", 
        "https://speech-meet-frontend.vercel.app",  # Your actual Vercel URL
        "https://speech-meet-frontend-*.vercel.app",  # Preview deployments
        "https://*.vercel.app",  # All Vercel domains
        "*"  # Temporary - allow all origins for testing
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add health check endpoint
@app.get("/health")
def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# Add root endpoint
@app.get("/")
def read_root():
    return {"message": "Speech Meet API is running", "version": "1.0.0"}

# --- Live Suggestions Engine ---
class LiveSuggestionsEngine:
    def __init__(self, nvidia_client):
        self.nvidia_client = nvidia_client
        self.transcript_buffer = deque(maxlen=50)  # Store last 50 lines
        self.processed_suggestions = set()  # Avoid duplicate suggestions
        self.last_analysis_time = 0
        self.analysis_cooldown = 10  # Seconds between analyses
        
        # Industry-specific jargon patterns
        self.industry_patterns = {
            'finance': [
                r'\b(?:ROI|return on investment|IRR|NPV|EBITDA|P&L|balance sheet|cash flow|equity|derivatives|arbitrage|hedging|portfolio|asset allocation|risk management|due diligence|compliance|regulatory|audit|forecasting|budget|variance|margin|leverage|liquidity|volatility|yield|dividend|capitalization|valuation|IPO|M&A|merger|acquisition)\b',
                r'\b(?:fiscal year|quarterly|annual report|earnings|revenue|profit margin|cost of capital|working capital|debt to equity|current ratio|gross margin|net income|operating expenses|capital expenditure|depreciation|amortization)\b'
            ],
            'technology': [
                r'\b(?:API|REST|GraphQL|microservices|cloud|AWS|Azure|GCP|Kubernetes|Docker|CI/CD|DevOps|agile|scrum|sprint|backlog|user story|epic|MVP|scalability|architecture|database|SQL|NoSQL|machine learning|AI|algorithm|data science|analytics|big data|ETL|data pipeline)\b',
                r'\b(?:frontend|backend|full-stack|framework|library|SDK|mobile app|web app|responsive design|UX|UI|prototype|wireframe|testing|debugging|deployment|staging|production|version control|git|repository|commit|branch|merge)\b'
            ],
            'healthcare': [
                r'\b(?:patient care|diagnosis|treatment|therapy|clinical trial|FDA|regulatory approval|medical device|pharmaceutical|drug development|efficacy|safety|adverse events|side effects|dosage|prescription|over-the-counter|generic|brand name)\b',
                r'\b(?:hospital|clinic|outpatient|inpatient|emergency room|ICU|surgery|procedure|medical record|EHR|EMR|HIPAA|compliance|quality assurance|accreditation|telemedicine|remote monitoring|medical imaging|radiology|pathology)\b'
            ],
            'legal': [
                r'\b(?:contract|agreement|terms and conditions|liability|indemnification|intellectual property|patent|trademark|copyright|trade secret|confidentiality|NDA|non-disclosure|compliance|regulatory|litigation|settlement|arbitration|mediation)\b',
                r'\b(?:due diligence|merger|acquisition|corporate law|securities|SEC|filing|disclosure|proxy|shareholder|board of directors|fiduciary duty|breach of contract|damages|injunction|jurisdiction|venue|governing law)\b'
            ],
            'marketing': [
                r'\b(?:ROI|return on ad spend|ROAS|CTR|click-through rate|conversion rate|CPC|cost per click|CPM|cost per mille|CPA|cost per acquisition|LTV|lifetime value|CAC|customer acquisition cost|funnel|lead generation|lead nurturing)\b',
                r'\b(?:brand awareness|brand equity|market share|target audience|demographics|psychographics|segmentation|positioning|messaging|campaign|creative|content marketing|social media|SEO|SEM|PPC|email marketing|automation)\b'
            ]
        }
    
    def detect_industry(self, text):
        """Detect the most likely industry based on jargon usage"""
        industry_scores = {}
        
        for industry, patterns in self.industry_patterns.items():
            score = 0
            for pattern in patterns:
                matches = len(re.findall(pattern, text, re.IGNORECASE))
                score += matches
            industry_scores[industry] = score
        
        if not industry_scores or max(industry_scores.values()) == 0:
            return 'general'
        
        return max(industry_scores, key=industry_scores.get)
    
    def extract_jargon_terms(self, text, industry):
        """Extract jargon terms from text based on industry"""
        jargon_terms = []
        
        if industry in self.industry_patterns:
            for pattern in self.industry_patterns[industry]:
                matches = re.findall(pattern, text, re.IGNORECASE)
                jargon_terms.extend(matches)
        
        # Remove duplicates and return unique terms
        return list(set([term.lower() for term in jargon_terms if len(term) > 2]))
    
    async def generate_live_suggestions(self, recent_transcript):
        """Generate live suggestions based on recent transcript"""
        try:
            # Detect industry
            full_text = " ".join(recent_transcript)
            industry = self.detect_industry(full_text)
            
            # Extract jargon terms
            jargon_terms = self.extract_jargon_terms(full_text, industry)
            
            # Create a unique key for this analysis
            analysis_key = f"{industry}_{hash(full_text[-500:])}"  # Use last 500 chars
            
            if analysis_key in self.processed_suggestions:
                return None
            
            self.processed_suggestions.add(analysis_key)
            
            # Clean old suggestions (keep only last 20)
            if len(self.processed_suggestions) > 20:
                old_suggestions = list(self.processed_suggestions)[:10]
                for old_key in old_suggestions:
                    self.processed_suggestions.remove(old_key)
            
            # Generate suggestions using NVIDIA NIM
            prompt = f"""You are an expert {industry} consultant providing live meeting insights. Analyze this recent meeting transcript and provide actionable suggestions.

Recent transcript:
{full_text[-800:]}  # Last 800 characters

Detected jargon terms: {', '.join(jargon_terms[:10])}
Industry context: {industry}

Provide a JSON response with exactly these keys:
1. "jargon_explanations": Array of 2-3 most important jargon terms with brief explanations
2. "meeting_insights": 2-3 key insights about where the meeting is heading
3. "action_suggestions": 2-3 actionable suggestions for participants
4. "industry": The detected industry

Format:
{{
  "jargon_explanations": [
    {{"term": "term1", "explanation": "brief explanation"}},
    {{"term": "term2", "explanation": "brief explanation"}}
  ],
  "meeting_insights": [
    "Insight about meeting direction 1",
    "Insight about meeting direction 2"
  ],
  "action_suggestions": [
    "Actionable suggestion 1",
    "Actionable suggestion 2"
  ],
  "industry": "{industry}"
}}

Keep explanations concise (1-2 sentences each). Focus on practical, immediate value."""

            completion = self.nvidia_client.chat.completions.create(
                model="meta/llama3-8b-instruct",
                messages=[
                    {"role": "system", "content": "You are a meeting insights expert. Respond only with valid JSON. Be concise and practical."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=800
            )
            
            response_text = completion.choices[0].message.content.strip()
            
            # Clean and parse JSON
            response_text = response_text.replace("```json", "").replace("```", "").strip()
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            
            if start_idx != -1 and end_idx != 0:
                json_text = response_text[start_idx:end_idx]
                suggestions_data = json.loads(json_text)
                
                # Add timestamp
                suggestions_data['timestamp'] = datetime.now().isoformat()
                
                return suggestions_data
            
        except Exception as e:
            print(f"Live suggestions error: {e}")
            return None
    
    def add_transcript_line(self, line):
        """Add a new transcript line to the buffer"""
        if line and line.strip():
            self.transcript_buffer.append(line.strip())
    
    async def should_generate_suggestions(self):
        """Check if we should generate new suggestions"""
        current_time = time.time()
        if current_time - self.last_analysis_time >= self.analysis_cooldown:
            if len(self.transcript_buffer) >= 5:  # Need at least 5 lines
                self.last_analysis_time = current_time
                return True
        return False

# --- NVIDIA Summarization Logic ---
class AnalyzeRequest(BaseModel):
    text: str

@app.post("/api/analyze")
def analyze_text(request: AnalyzeRequest):
    try:
        completion = nvidia_client.chat.completions.create(
            model="meta/llama3-8b-instruct",
            messages=[
                {
                    "role": "system", 
                    "content": """You are an expert meeting analyst, provide a detailed analysis of the meeting content, make sure its in detail atleast 5-6 lines and start every message with "The summary of the meeting is:".
                      You must respond with ONLY a valid JSON object containing exactly two keys: 'summary' and 'sentiment'.

Example format:
{
  "summary": "Brief summary of the meeting content...",
  "sentiment": "positive"
}

Rules:
- sentiment must be one of: "positive", "negative", or "neutral"
- Do not include any text outside the JSON object
- Do not use markdown formatting or code blocks
- Ensure the JSON is properly formatted with quotes around keys and string values"""
                },
                {
                    "role": "user", 
                    "content": f"Analyze this meeting transcript and provide a summary and overall sentiment:\n\n{request.text}"
                }
            ],
            temperature=0.2,
            max_tokens=2048
        )
        response_text = completion.choices[0].message.content.strip()
        
        # Clean up the response to extract JSON
        response_text = response_text.replace("```json", "").replace("```", "").strip()
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}') + 1
        
        if start_idx != -1 and end_idx != 0:
            json_text = response_text[start_idx:end_idx]
        else:
            json_text = response_text
        
        try:
            analysis_data = json.loads(json_text)
            if not isinstance(analysis_data, dict):
                raise ValueError("Response is not a JSON object")
            
            if 'summary' not in analysis_data:
                analysis_data['summary'] = "Could not generate summary from the provided transcript."
            if 'sentiment' not in analysis_data:
                analysis_data['sentiment'] = "neutral"
            
            valid_sentiments = ['positive', 'negative', 'neutral']
            if analysis_data['sentiment'].lower() not in valid_sentiments:
                analysis_data['sentiment'] = 'neutral'
            
        except (json.JSONDecodeError, ValueError) as json_error:
            print(f"JSON parsing failed: {json_error}")
            analysis_data = {
                "summary": "Analysis completed but response format was invalid.",
                "sentiment": "neutral"
            }
        
        return {"analysis": analysis_data}
        
    except Exception as e:
        print(f"Analysis error: {e}")
        traceback.print_exc()
        fallback_analysis = {
            "summary": "Unable to analyze the transcript due to a technical error.",
            "sentiment": "neutral"
        }
        return {"analysis": fallback_analysis}

# --- Smart Real-time Diarization using AssemblyAI Batch Processing ---
class SmartDiarization:
    def __init__(self, api_key):
        self.api_key = api_key
        self.audio_buffer = []
        self.buffer_size = 5 * 16000 * 2  # 5 seconds of 16kHz 16-bit audio
        self.speaker_timeline = {}
        self.current_speakers = {}
        self.processing = False
        self.is_paused = False  # Add pause state
        
    def pause(self):
        """Pause the diarization processing"""
        self.is_paused = True
        print("Smart diarization paused")
        
    def resume(self):
        """Resume the diarization processing"""
        self.is_paused = False
        print("Smart diarization resumed")
        
    def add_audio_chunk(self, audio_data):
        """Add audio data to buffer"""
        if self.is_paused:
            return  # Don't process audio when paused
            
        self.audio_buffer.extend(audio_data)
        
        # If buffer is full, process it
        if len(self.audio_buffer) >= self.buffer_size and not self.processing:
            self._process_buffer()
    
    def _process_buffer(self):
        """Process buffer with AssemblyAI batch API for diarization"""
        if not self.audio_buffer or self.is_paused:
            return
            
        self.processing = True
        
        # Run in background thread to avoid blocking
        thread = Thread(target=self._process_buffer_background)
        thread.daemon = True
        thread.start()
    
    def _process_buffer_background(self):
        """Background processing of audio buffer"""
        try:
            if self.is_paused:
                self.processing = False
                return
                
            # Create temporary WAV file
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                # Convert raw audio to WAV format
                with wave.open(temp_file.name, 'wb') as wav_file:
                    wav_file.setnchannels(1)  # Mono
                    wav_file.setsampwidth(2)  # 16-bit
                    wav_file.setframerate(16000)  # 16kHz
                    wav_file.writeframes(bytes(self.audio_buffer[:self.buffer_size]))
                
                # Upload to AssemblyAI
                response = self._upload_and_transcribe(temp_file.name)
                
                if response and 'utterances' in response and not self.is_paused:
                    # Update speaker timeline
                    current_time = time.time()
                    for utterance in response['utterances']:
                        speaker_id = utterance.get('speaker', 'A')
                        self.speaker_timeline[current_time + utterance['start']] = speaker_id
                
                # Clean up
                os.unlink(temp_file.name)
                
            # Remove processed data from buffer
            self.audio_buffer = self.audio_buffer[self.buffer_size:]
            
        except Exception as e:
            print(f"Background processing error: {e}")
        finally:
            self.processing = False
    
    def _upload_and_transcribe(self, file_path):
        """Upload audio file and get diarization results"""
        try:
            # Step 1: Upload file
            upload_url = "https://api.assemblyai.com/v2/upload"
            
            with open(file_path, 'rb') as f:
                upload_response = requests.post(
                    upload_url,
                    files={'file': f},
                    headers={'authorization': self.api_key}
                )
            
            if upload_response.status_code != 200:
                print(f"Upload failed: {upload_response.text}")
                return None
                
            audio_url = upload_response.json()['upload_url']
            
            # Step 2: Request transcription with diarization
            transcript_request = {
                'audio_url': audio_url,
                'speaker_labels': True,
                'speakers_expected': 6
            }
            
            transcript_response = requests.post(
                'https://api.assemblyai.com/v2/transcript',
                json=transcript_request,
                headers={
                    'authorization': self.api_key,
                    'content-type': 'application/json'
                }
            )
            
            if transcript_response.status_code != 200:
                print(f"Transcript request failed: {transcript_response.text}")
                return None
                
            transcript_id = transcript_response.json()['id']
            
            # Step 3: Poll for results (simplified - in production, use webhooks)
            for _ in range(30):  # Wait up to 30 seconds
                result_response = requests.get(
                    f'https://api.assemblyai.com/v2/transcript/{transcript_id}',
                    headers={'authorization': self.api_key}
                )
                
                if result_response.status_code == 200:
                    result = result_response.json()
                    if result['status'] == 'completed':
                        return result
                    elif result['status'] == 'error':
                        print(f"Transcription error: {result.get('error')}")
                        return None
                
                time.sleep(1)
            
            print("Transcription timed out")
            return None
            
        except Exception as e:
            print(f"Upload and transcribe error: {e}")
            return None
    
    def get_current_speaker(self):
        """Get the most likely current speaker based on timeline"""
        if not self.speaker_timeline:
            return "Speaker-A"
        
        current_time = time.time()
        
        # Find the most recent speaker assignment
        recent_speakers = [
            (timestamp, speaker) 
            for timestamp, speaker in self.speaker_timeline.items() 
            if current_time - timestamp < 10  # Within last 10 seconds
        ]
        
        if recent_speakers:
            # Get the most recent speaker
            recent_speakers.sort(key=lambda x: x[0], reverse=True)
            speaker_id = recent_speakers[0][1]
            return f"Speaker-{speaker_id}"
        
        return "Speaker-A"

# --- Enhanced WebSocket with Smart Diarization and Live Suggestions ---
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket connection accepted")
    
    # Import AssemblyAI streaming for transcription
    from assemblyai.streaming.v3 import (
        StreamingClient,
        StreamingClientOptions,
        StreamingParameters,
        StreamingEvents,
        TurnEvent,
        StreamingError
    )
    
    is_connected = True
    is_transcription_paused = False  # Add transcription pause state
    transcript_queue = asyncio.Queue()
    suggestions_queue = asyncio.Queue()  # New queue for suggestions
    assemblyai_client = None
    current_loop = asyncio.get_running_loop()
    
    # Initialize smart diarization and live suggestions
    smart_diarization = SmartDiarization(ASSEMBLYAI_API_KEY)
    suggestions_engine = LiveSuggestionsEngine(nvidia_client)
    
    # Speaker tracking
    recent_transcripts = deque(maxlen=10)
    
    def on_turn(client, event: TurnEvent):
        """Handle transcript events with smart diarization"""
        if not is_connected or is_transcription_paused:
            return
        
        if event.end_of_turn and event.transcript:
            clean_transcript = event.transcript.strip()
            
            # Get speaker from smart diarization
            speaker_label = smart_diarization.get_current_speaker()
            
            formatted_transcript = f"[{speaker_label}]: {clean_transcript}"
            
            if formatted_transcript not in recent_transcripts:
                print(f"Smart diarization result: {formatted_transcript}")
                recent_transcripts.append(formatted_transcript)
                
                # Add to suggestions engine
                suggestions_engine.add_transcript_line(formatted_transcript)
                
                try:
                    asyncio.run_coroutine_threadsafe(
                        transcript_queue.put(formatted_transcript + "\n"),
                        current_loop
                    )
                    
                    # Check if we should generate suggestions
                    asyncio.run_coroutine_threadsafe(
                        check_and_generate_suggestions(),
                        current_loop
                    )
                    
                except Exception as e:
                    print(f"Error putting transcript in queue: {e}")
    
    async def check_and_generate_suggestions():
        """Check if we should generate suggestions and do so"""
        try:
            if await suggestions_engine.should_generate_suggestions():
                print("Generating live suggestions...")
                suggestions = await suggestions_engine.generate_live_suggestions(
                    list(suggestions_engine.transcript_buffer)
                )
                
                if suggestions:
                    print(f"Generated suggestions: {suggestions.get('industry', 'unknown')} industry")
                    await suggestions_queue.put(json.dumps({
                        'type': 'suggestions',
                        'data': suggestions
                    }))
                    
        except Exception as e:
            print(f"Error generating suggestions: {e}")
    
    def on_error(client, error: StreamingError):
        """Handle errors from AssemblyAI"""
        print(f"AssemblyAI error: {error}")
        try:
            asyncio.run_coroutine_threadsafe(
                transcript_queue.put(f"[Error: {error}]\n"),
                current_loop
            )
        except Exception as e:
            print(f"Error putting error in queue: {e}")
    
    async def message_handler():
        """Handle incoming WebSocket messages (both audio and text)"""
        nonlocal is_connected, is_transcription_paused
        try:
            print("Message handler started")
            audio_count = 0
            
            while is_connected and assemblyai_client:
                try:
                    # Check WebSocket state before trying to receive
                    if hasattr(websocket, 'client_state'):
                        from starlette.websockets import WebSocketState
                        if websocket.client_state == WebSocketState.DISCONNECTED:
                            print("WebSocket is disconnected, stopping message handler")
                            is_connected = False
                            break
                    
                    # Use receive() to handle both text and binary messages
                    message = await asyncio.wait_for(
                        websocket.receive(),
                        timeout=5.0
                    )
                    
                    # Check for disconnect message
                    if message.get('type') == 'websocket.disconnect':
                        print("Received disconnect message")
                        is_connected = False
                        break
                    
                    if message.get('type') == 'websocket.receive':
                        # Handle text messages (pause/resume commands)
                        if 'text' in message:
                            command = message['text'].strip().lower()
                            print(f"Received command: {command}")
                            
                            if command == 'pause':
                                is_transcription_paused = True
                                smart_diarization.pause()
                                print("Transcription and diarization paused")
                                
                            elif command == 'resume':
                                is_transcription_paused = False
                                smart_diarization.resume()
                                print("Transcription and diarization resumed")
                                
                        # Handle binary messages (audio data)
                        elif 'bytes' in message:
                            if not is_transcription_paused:
                                audio_data = message['bytes']
                                audio_count += 1
                                
                                # Send to AssemblyAI streaming for real-time transcription
                                loop = asyncio.get_event_loop()
                                await loop.run_in_executor(None, assemblyai_client.stream, audio_data)
                                
                                # Send to smart diarization for speaker detection
                                await loop.run_in_executor(
                                    None, 
                                    smart_diarization.add_audio_chunk, 
                                    audio_data
                                )
                                
                                if audio_count <= 5 or audio_count % 100 == 0:
                                    print(f"Processing audio chunk {audio_count} with smart diarization")
                            else:
                                # Still receive audio data but don't process when paused
                                print("Audio received but transcription is paused")
                    
                except asyncio.TimeoutError:
                    # Only send ping if connection is still active
                    if is_connected:
                        try:
                            await websocket.send_text("ping")
                        except Exception as ping_error:
                            print(f"Ping failed: {ping_error}")
                            is_connected = False
                            break
                    continue
                except WebSocketDisconnect:
                    print("WebSocket disconnected")
                    is_connected = False
                    break
                except ConnectionError:
                    print("Connection error occurred")
                    is_connected = False
                    break
                except Exception as e:
                    print(f"Message handler error: {e}")
                    # Check if it's a connection-related error
                    if "disconnect" in str(e).lower() or "closed" in str(e).lower():
                        print("Connection-related error, stopping message handler")
                        is_connected = False
                        break
                    continue
                    
        except Exception as e:
            print(f"Message handler outer error: {e}")
            traceback.print_exc()
        finally:
            is_connected = False
            print("Message handler ended")
    
    async def transcript_forwarder():
        """Forward transcripts to client"""
        nonlocal is_connected
        try:
            print("Transcript forwarder started")
            
            while is_connected:
                try:
                    # Check WebSocket state before trying to send
                    if hasattr(websocket, 'client_state'):
                        from starlette.websockets import WebSocketState
                        if websocket.client_state == WebSocketState.DISCONNECTED:
                            print("WebSocket is disconnected, stopping transcript forwarder")
                            is_connected = False
                            break
                    
                    transcript = await asyncio.wait_for(
                        transcript_queue.get(),
                        timeout=1.0
                    )
                    
                    if is_connected and not is_transcription_paused:
                        try:
                            await websocket.send_text(transcript)
                            print(f"Forwarded smart transcript: {transcript.strip()}")
                        except Exception as send_error:
                            print(f"Failed to send transcript: {send_error}")
                            if "disconnect" in str(send_error).lower() or "closed" in str(send_error).lower():
                                is_connected = False
                                break
                        
                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    print(f"Transcript forwarder error: {e}")
                    # Check if it's a connection-related error
                    if "disconnect" in str(e).lower() or "closed" in str(e).lower():
                        print("Connection-related error in transcript forwarder")
                        is_connected = False
                        break
                    continue
                    
        except Exception as e:
            print(f"Transcript forwarder outer error: {e}")
            traceback.print_exc()
        finally:
            is_connected = False
            print("Transcript forwarder ended")
    
    async def suggestions_forwarder():
        """Forward live suggestions to client"""
        nonlocal is_connected
        try:
            print("Suggestions forwarder started")
            
            while is_connected:
                try:
                    # Check WebSocket state before trying to send
                    if hasattr(websocket, 'client_state'):
                        from starlette.websockets import WebSocketState
                        if websocket.client_state == WebSocketState.DISCONNECTED:
                            print("WebSocket is disconnected, stopping suggestions forwarder")
                            is_connected = False
                            break
                    
                    suggestion = await asyncio.wait_for(
                        suggestions_queue.get(),
                        timeout=2.0
                    )
                    
                    if is_connected and not is_transcription_paused:
                        try:
                            await websocket.send_text(suggestion)
                            print(f"Forwarded live suggestion")
                        except Exception as send_error:
                            print(f"Failed to send suggestion: {send_error}")
                            if "disconnect" in str(send_error).lower() or "closed" in str(send_error).lower():
                                is_connected = False
                                break
                        
                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    print(f"Suggestions forwarder error: {e}")
                    # Check if it's a connection-related error
                    if "disconnect" in str(e).lower() or "closed" in str(e).lower():
                        print("Connection-related error in suggestions forwarder")
                        is_connected = False
                        break
                    continue
                    
        except Exception as e:
            print(f"Suggestions forwarder outer error: {e}")
            traceback.print_exc()
        finally:
            is_connected = False
            print("Suggestions forwarder ended")
    
    # Main execution
    handler_task = None
    transcript_task = None
    suggestions_task = None
    
    try:
        print("Setting up smart diarization system with live suggestions...")
        
        # Setup AssemblyAI streaming for transcription
        options = StreamingClientOptions(
            api_key=ASSEMBLYAI_API_KEY,
            api_host="streaming.assemblyai.com"
        )
        assemblyai_client = StreamingClient(options)
        
        assemblyai_client.on(StreamingEvents.Turn, on_turn)
        assemblyai_client.on(StreamingEvents.Error, on_error)
        
        connection_result = assemblyai_client.connect(
            StreamingParameters(
                sample_rate=16000,
                format_turns=True
            )
        )
        
        if asyncio.iscoroutine(connection_result):
            await connection_result
        
        print("Smart diarization + live suggestions system connected successfully!")
        
        handler_task = asyncio.create_task(message_handler())
        transcript_task = asyncio.create_task(transcript_forwarder())
        suggestions_task = asyncio.create_task(suggestions_forwarder())
        
        done, pending = await asyncio.wait(
            [handler_task, transcript_task, suggestions_task],
            return_when=asyncio.FIRST_COMPLETED
        )
        
        for task in pending:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
                
    except Exception as e:
        print(f"Setup error: {e}")
        traceback.print_exc()
    finally:
        is_connected = False
        print("Starting cleanup...")
        
        # Cleanup tasks
        if handler_task and not handler_task.done():
            handler_task.cancel()
            try:
                await handler_task
            except asyncio.CancelledError:
                pass
        
        if transcript_task and not transcript_task.done():
            transcript_task.cancel()
            try:
                await transcript_task
            except asyncio.CancelledError:
                pass
                
        if suggestions_task and not suggestions_task.done():
            suggestions_task.cancel()
            try:
                await suggestions_task
            except asyncio.CancelledError:
                pass
        
        # Cleanup AssemblyAI
        if assemblyai_client:
            try:
                disconnect_result = assemblyai_client.disconnect(terminate=True)
                if asyncio.iscoroutine(disconnect_result):
                    await disconnect_result
            except Exception as e:
                print(f"Error during AssemblyAI disconnect: {e}")
        
        try:
            if hasattr(websocket, 'client_state'):
                from starlette.websockets import WebSocketState
                if websocket.client_state != WebSocketState.DISCONNECTED:
                    await websocket.close()
            else:
                await websocket.close()
        except Exception as e:
            print(f"Error closing WebSocket: {e}")
            # WebSocket might already be closed, which is fine
        
        print("Smart diarization + live suggestions session cleanup complete")