import React, { useState, useEffect, useRef } from 'react';
import './App.css';

const API_URL = '/api'; // Adjust as needed

function App() {
  const [isRecording, setIsRecording] = useState(false);
  const [transcript, setTranscript] = useState('');
  const [summary, setSummary] = useState('');
  const [sentiment, setSentiment] = useState('');
  const [error, setError] = useState('');
  const [isConnecting, setIsConnecting] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  
  // Live suggestions state
  const [liveSuggestions, setLiveSuggestions] = useState([]);
  const [showSuggestions, setShowSuggestions] = useState(true);
  const [currentIndustry, setCurrentIndustry] = useState('general');
  const [suggestionsMinimized, setSuggestionsMinimized] = useState(false);
  
  const ws = useRef(null);
  const audioContext = useRef(null);
  const processor = useRef(null);
  const streamRef = useRef(null);
  const suggestionsEndRef = useRef(null);

  const startMeeting = async () => {
    if (isConnecting || isRecording) return;
    try {
      setIsConnecting(true);
      setIsRecording(true);
      setTranscript('');
      setSummary('');
      setSentiment('');
      setError('');
      setLiveSuggestions([]);
      
      const stream = await navigator.mediaDevices.getUserMedia({ 
        audio: { sampleRate: 16000, channelCount: 1 }
      });
      streamRef.current = stream;

      const getWsUrl = () => {
          if (import.meta.env.VITE_WS_URL) {
            return import.meta.env.VITE_WS_URL; // Make sure this is now 'ws://localhost:8000/api/ws'
          }
          const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
          const host = window.location.host;
          return `${protocol}//${host}/api/ws`; // <-- The important change is here
      };

      ws.current = new WebSocket(getWsUrl());

      ws.current.onopen = () => {
        setIsConnecting(false);
        setupAudioProcessing();
      };
      
      ws.current.onmessage = (event) => {
        if (event.data === 'ping') return;
        
        // Check if it's a suggestions message
        try {
          const messageData = JSON.parse(event.data);
          if (messageData.type === 'suggestions') {
            const suggestion = {
              ...messageData.data,
              id: Date.now(),
              timestamp: new Date().toLocaleTimeString()
            };
            setLiveSuggestions(prev => [...prev, suggestion]);
            setCurrentIndustry(messageData.data.industry || 'general');
            
            // Auto-scroll suggestions
            setTimeout(() => {
              suggestionsEndRef.current?.scrollIntoView({ behavior: 'smooth' });
            }, 100);
            
            return;
          }
        } catch (e) {
          // Not a JSON message, treat as transcript
        }
        
        // Regular transcript message
        setTranscript(prev => prev + event.data);
      };
      
      ws.current.onerror = (err) => setError("WebSocket error. Check the console.");
      ws.current.onclose = () => console.log("WebSocket disconnected.");
      
      const setupAudioProcessing = () => {
        audioContext.current = new (window.AudioContext)({ sampleRate: 16000 });
        const source = audioContext.current.createMediaStreamSource(streamRef.current);
        processor.current = audioContext.current.createScriptProcessor(4096, 1, 1);
        
        processor.current.onaudioprocess = (e) => {
          if (ws.current && ws.current.readyState === WebSocket.OPEN && !isPaused) {
            const inputData = e.inputBuffer.getChannelData(0);
            const downsampledBuffer = new Int16Array(inputData.length);
            for (let i = 0; i < inputData.length; i++) {
              const sample = Math.max(-1, Math.min(1, inputData[i]));
              downsampledBuffer[i] = sample * 0x7FFF;
            }
            ws.current.send(downsampledBuffer.buffer);
          }
        };
        source.connect(processor.current);
        processor.current.connect(audioContext.current.destination);
      };
    } catch (e) {
      console.error('Failed to start meeting:', e);
      setIsRecording(false);
      setIsConnecting(false);
      setError("Could not start recording: " + e.message);
    }
  };

  const pauseTranscription = () => {
    setIsPaused(true);
    if (ws.current && ws.current.readyState === WebSocket.OPEN) {
      ws.current.send('pause');
    }
  };

  const resumeTranscription = () => {
    setIsPaused(false);
    if (ws.current && ws.current.readyState === WebSocket.OPEN) {
      ws.current.send('resume');
    }
  };

  const stopMeeting = () => {
    setIsRecording(false);
    setIsConnecting(false);
    setIsPaused(false);
    if (ws.current) ws.current.close();
    if (processor.current) processor.current.disconnect();
    if (audioContext.current) audioContext.current.close();
    if (streamRef.current) streamRef.current.getTracks().forEach(track => track.stop());
  };

  const handleAnalyze = async () => {
    if (!transcript.trim()) return;
    setIsAnalyzing(true);
    try {
      const response = await fetch(`${API_URL}/api/analyze`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ text: transcript }),
      });
      
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      
      const data = await response.json();
      console.log('Analysis response:', data);
      
      if (data && data.analysis) {
        setSummary(data.analysis.summary || 'No summary available');
        setSentiment(data.analysis.sentiment || 'neutral');
      } else {
        setSummary(data.summary || 'No summary available');
        setSentiment(data.sentiment || 'neutral');
      }
    } catch (err) {
      console.error('Analysis error:', err);
      setError("Failed to get analysis: " + err.message);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const clearSuggestions = () => {
    setLiveSuggestions([]);
  };

  const getIndustryIcon = (industry) => {
    const icons = {
      finance: '💰',
      technology: '💻',
      healthcare: '🏥',
      legal: '⚖️',
      marketing: '📈',
      general: '💼'
    };
    return icons[industry] || icons.general;
  };

  useEffect(() => {
    return () => {
      if (isRecording) stopMeeting();
    };
  }, []);

  return (
    <div className="App">
      <div className="app-container">
        <header className="header">
          <div className="header-content">
            <h1 className="main-title">Meeting Monitor</h1>
            <p className="subtitle">Real-time transcription with AI-powered insights & live suggestions</p>
          </div>
        </header>
        
        <main className="main-content">
          {/* Control Panel */}
          <div className="control-panel">
            <div className="control-buttons">
              {isConnecting ? (
                <button disabled className="btn btn-connecting">
                  <span className="btn-icon"></span>
                  Connecting...
                </button>
              ) : isRecording ? (
                <div className="recording-controls">
                  <div className="main-controls">
                    {isPaused ? (
                      <button onClick={resumeTranscription} className="btn btn-resume">
                        <span className="btn-icon">▶️</span>
                        Resume
                      </button>
                    ) : (
                      <button onClick={pauseTranscription} className="btn btn-pause">
                        <span className="btn-icon">⏸️</span>
                        Pause
                      </button>
                    )}
                    <button onClick={stopMeeting} className="btn btn-stop">
                      <span className="btn-icon">⏹️</span>
                      Stop Meeting
                    </button>
                  </div>
                  <div className="recording-indicator">
                    <div className={`pulse-dot ${isPaused ? 'paused' : ''}`}></div>
                    <span>{isPaused ? 'Paused' : 'Recording Live'}</span>
                    {currentIndustry !== 'general' && (
                      <div className={`industry-badge industry-${currentIndustry}`}>
                        <span className="industry-icon">{getIndustryIcon(currentIndustry)}</span>
                        <span className="industry-name">{currentIndustry}</span>
                      </div>
                    )}
                  </div>
                </div>
              ) : (
                <button onClick={startMeeting} className="btn btn-start">
                  <span className="btn-icon"></span>
                  Start Live Meeting
                </button>
              )}
            </div>
            
            {error && (
              <div className="error-message">
                <span className="error-icon">⚠️</span>
                {error}
              </div>
            )}
          </div>

          {/* Main Content Grid */}
          <div className="content-grid">
            {/* Live Transcript */}
            <div className="transcript-section">
              <div className="card transcript-card">
                <div className="card-header">
                  <h2 className="card-title">
                     Live Transcript
                    {isRecording && !isPaused && <span className="live-badge">LIVE</span>}
                    {isRecording && isPaused && <span className="paused-badge">PAUSED</span>}
                  </h2>
                </div>
                <div className="card-content">
                  <div className="transcript-display">
                    {transcript ? (
                      <div className="transcript-lines">
                        {transcript.split('\n').filter(line => line.trim()).map((line, index) => {
                          const speakerMatch = line.match(/^\[([^\]]+)\]:\s*(.*)$/);
                          if (speakerMatch) {
                            const [, speaker, text] = speakerMatch;
                            return (
                              <div key={index} className="transcript-line">
                                <span className={`speaker-label speaker-${speaker.toLowerCase()}`}>
                                  {speaker}:
                                </span>
                                <span className="transcript-text">{text}</span>
                              </div>
                            );
                          } else {
                            return (
                              <div key={index} className="transcript-line">
                                <span className="transcript-text">{line}</span>
                              </div>
                            );
                          }
                        })}
                      </div>
                    ) : (
                      <div className="empty-state">
                        <div className="empty-icon">🎙️</div>
                        <p>Transcript with speaker identification will appear here...</p>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>

            {/* Live Suggestions Panel */}
            {showSuggestions && (
              <div className="suggestions-section">
                <div className="suggestions-panel">
                  <div className="suggestions-header">
                    <div className="suggestions-title">
                      <span className="suggestions-icon">🤖</span>
                      <h3>Live Insights</h3>
                      {isRecording && <div className="suggestions-pulse"></div>}
                    </div>
                    <div className="suggestions-controls">
                      <button
                        onClick={() => setSuggestionsMinimized(!suggestionsMinimized)}
                        className="suggestions-control-btn"
                        title={suggestionsMinimized ? 'Expand' : 'Minimize'}
                      >
                        {suggestionsMinimized ? '↗️' : '↙️'}
                      </button>
                      <button
                        onClick={clearSuggestions}
                        className="suggestions-control-btn"
                        title="Clear suggestions"
                      >
                        🗑️
                      </button>
                      <button
                        onClick={() => setShowSuggestions(false)}
                        className="suggestions-control-btn"
                        title="Close panel"
                      >
                        ✕
                      </button>
                    </div>
                  </div>
                  
                  {!suggestionsMinimized && (
                    <div className="suggestions-content">
                      <div className="suggestions-list">
                        {liveSuggestions.length === 0 ? (
                          <div className="suggestions-empty">
                            <div className="suggestions-empty-icon">💡</div>
                            <p>Live insights and jargon explanations will appear here as the meeting progresses...</p>
                          </div>
                        ) : (
                          liveSuggestions.map((suggestion) => (
                            <div key={suggestion.id} className="suggestion-item">
                              <div className="suggestion-header">
                                <div className={`suggestion-industry industry-${suggestion.industry}`}>
                                  <span className="suggestion-industry-icon">
                                    {getIndustryIcon(suggestion.industry)}
                                  </span>
                                  <span className="suggestion-industry-name">
                                    {suggestion.industry}
                                  </span>
                                </div>
                                <span className="suggestion-timestamp">{suggestion.timestamp}</span>
                              </div>
                              
                              {suggestion.jargon_explanations && suggestion.jargon_explanations.length > 0 && (
                                <div className="suggestion-section">
                                  <h4 className="suggestion-section-title">📚 Jargon Explained</h4>
                                  <div className="jargon-list">
                                    {suggestion.jargon_explanations.map((item, idx) => (
                                      <div key={idx} className="jargon-item">
                                        <span className="jargon-term">{item.term}</span>
                                        <p className="jargon-explanation">{item.explanation}</p>
                                      </div>
                                    ))}
                                  </div>
                                </div>
                              )}
                              
                              {suggestion.meeting_insights && suggestion.meeting_insights.length > 0 && (
                                <div className="suggestion-section">
                                  <h4 className="suggestion-section-title">🎯 Meeting Direction</h4>
                                  <ul className="insights-list">
                                    {suggestion.meeting_insights.map((insight, idx) => (
                                      <li key={idx} className="insight-item">
                                        <span className="insight-bullet">•</span>
                                        <span className="insight-text">{insight}</span>
                                      </li>
                                    ))}
                                  </ul>
                                </div>
                              )}
                              
                              {suggestion.action_suggestions && suggestion.action_suggestions.length > 0 && (
                                <div className="suggestion-section">
                                  <h4 className="suggestion-section-title">💡 Suggestions</h4>
                                  <ul className="actions-list">
                                    {suggestion.action_suggestions.map((action, idx) => (
                                      <li key={idx} className="action-item">
                                        <span className="action-arrow">→</span>
                                        <span className="action-text">{action}</span>
                                      </li>
                                    ))}
                                  </ul>
                                </div>
                              )}
                            </div>
                          ))
                        )}
                        <div ref={suggestionsEndRef} />
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Toggle Suggestions Button (when hidden) */}
          {!showSuggestions && isRecording && (
            <div className="suggestions-toggle">
              <button
                onClick={() => setShowSuggestions(true)}
                className="btn-toggle-suggestions"
                title="Show live suggestions"
              >
                🤖 Show Insights
              </button>
            </div>
          )}

          {/* Analysis Section */}
          {!isRecording && transcript && (
            <div className="analysis-section">
              <button 
                onClick={handleAnalyze} 
                disabled={isAnalyzing}
                className={`btn btn-analyze ${isAnalyzing ? 'analyzing' : ''}`}
              >
                <span className="btn-icon">🤖</span>
                {isAnalyzing ? 'Analyzing with AI...' : 'Analyze with NVIDIA NIM'}
              </button>

              {(summary || sentiment) && (
                <div className="results-grid">
                  {sentiment && (
                    <div className="card sentiment-card">
                      <div className="card-header">
                        <h3 className="card-title">Overall Sentiment</h3>
                      </div>
                      <div className="card-content">
                        <div className={`sentiment-display sentiment-${sentiment?.toLowerCase()}`}>
                          <div className="sentiment-icon">
                            {sentiment?.toLowerCase() === 'positive' ? '😊' : 
                             sentiment?.toLowerCase() === 'negative' ? '😞' : '😐'}
                          </div>
                          <span className="sentiment-text">{sentiment}</span>
                        </div>
                      </div>
                    </div>
                  )}

                  {summary && (
                    <div className="card summary-card">
                      <div className="card-header">
                        <h3 className="card-title">Meeting Summary</h3>
                      </div>
                      <div className="card-content">
                        <div className="summary-text">
                          {summary}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;