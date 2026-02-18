import React, { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import { apiClient } from '../api/client';
import './ChatInterface.css';

function ChatInterface({ systemReady }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [showSources, setShowSources] = useState({});
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!input.trim() || loading) return;

    const userMessage = {
      role: 'user',
      content: input,
      timestamp: new Date().toISOString(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setInput('');
    setLoading(true);

    try {
      const chatHistory = messages.map(msg => ({
        role: msg.role,
        content: msg.content
      }));

      const response = await apiClient.query(input, chatHistory, true);
      
      const assistantMessage = {
        role: 'assistant',
        content: response.data.answer,
        sources: response.data.sources,
        timestamp: new Date().toISOString(),
        responseTime: response.data.response_time,
        inputTokens: response.data.input_tokens,
        outputTokens: response.data.output_tokens,
      };

      setMessages((prev) => [...prev, assistantMessage]);
    } catch (error) {
      console.error('Query failed:', error);
      const errorMessage = {
        role: 'assistant',
        content: `Error: ${error.response?.data?.detail || error.message}`,
        error: true,
        timestamp: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setLoading(false);
    }
  };

  const toggleSources = (index) => {
    setShowSources((prev) => ({
      ...prev,
      [index]: !prev[index],
    }));
  };

  const clearChat = () => {
    if (window.confirm('Clear chat history?')) {
      setMessages([]);
      setShowSources({});
    }
  };

  if (!systemReady) {
    return (
      <div className="chat-container">
        <div className="chat-empty">
          <h2>⚠️ No Documents Indexed</h2>
          <p>Please upload PDFs first to start chatting.</p>
        </div>
      </div>
    );
  }

  return (
    <div className="chat-container">
      <div className="chat-header">
        <div className="header-left">
          <h2>Chat with your documents</h2>
        </div>
        {messages.length > 0 && (
          <button onClick={clearChat} className="clear-btn">
            🗑️ Clear
          </button>
        )}
      </div>

      <div className="chat-messages">
        {messages.length === 0 && (
          <div className="chat-welcome">
            <h3>👋 Welcome!</h3>
            <p>Ask me anything about your documents.</p>
            <div className="example-questions">
              <p><strong>Example questions:</strong></p>
              <ul>
                <li>What is this document about?</li>
                <li>Summarize the key points</li>
                <li>What does it say about [topic]?</li>
              </ul>
            </div>
          </div>
        )}

        {messages.map((message, index) => (
          <div key={index} className={`message ${message.role}`}>
            <div className="message-content">
              <div className="message-text">
                {message.role === 'assistant' ? (
                  <ReactMarkdown
                    components={{
                      p: ({children}) => <p style={{margin: '0.5em 0'}}>{children}</p>,
                    }}
                  >
                    {message.content}
                  </ReactMarkdown>
                ) : (
                  message.content
                )}
              </div>
              
              {message.role === 'assistant' && (message.responseTime || message.inputTokens || message.outputTokens) && (
                <div className="message-metadata">
                  {message.responseTime && (
                    <span className="meta-item" title="Response time">
                      ⏱️ {message.responseTime}s
                    </span>
                  )}
                  {message.inputTokens && (
                    <span className="meta-item" title="Input tokens">
                      📥 {message.inputTokens} tokens
                    </span>
                  )}
                  {message.outputTokens && (
                    <span className="meta-item" title="Output tokens">
                      📤 {message.outputTokens} tokens
                    </span>
                  )}
                </div>
              )}
              
              {message.sources && message.sources.length > 0 && (
                <div className="message-sources">
                  <button 
                    onClick={() => toggleSources(index)}
                    className="sources-toggle"
                  >
                    📚 {message.sources.length} source{message.sources.length > 1 ? 's' : ''}
                    {showSources[index] ? ' ▼' : ' ▶'}
                  </button>
                  
                  {showSources[index] && (
                    <div className="sources-list">
                      {message.sources.map((source, i) => (
                        <div key={i} className="source-item">
                          <div className="source-meta">
                            {source.source && <span>📄 {source.source}</span>}
                            {source.page && <span>Page {source.page}</span>}
                          </div>
                          <div className="source-content">{source.content}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
            <div className="message-timestamp">
              {new Date(message.timestamp).toLocaleTimeString()}
            </div>
          </div>
        ))}

        {loading && (
          <div className="message assistant loading">
            <div className="typing-indicator">
              <span></span>
              <span></span>
              <span></span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      <form onSubmit={handleSubmit} className="chat-input-form">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question..."
          className="chat-input"
          disabled={loading}
        />
        <button type="submit" disabled={loading || !input.trim()} className="send-btn">
          {loading ? '⏳' : '➤'}
        </button>
      </form>
    </div>
  );
}

export default ChatInterface;
