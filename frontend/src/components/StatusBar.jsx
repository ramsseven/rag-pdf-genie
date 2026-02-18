import React from 'react';
import './StatusBar.css';

function StatusBar({ status, onRefresh }) {
  if (!status) return null;

  return (
    <div className="status-bar">
      <div className="status-items">
        <div className="status-item">
          <span className={`status-dot ${status.llm_connected ? 'green' : 'red'}`}></span>
          <span>LLM ({status.llm_provider || 'unknown'}): {status.llm_connected ? 'Connected' : 'Disconnected'}</span>
        </div>
        
        <div className="status-item">
          <span className={`status-dot ${status.vector_db_exists ? 'green' : 'yellow'}`}></span>
          <span>Vector DB ({status.vector_db_provider || 'unknown'}): {status.vector_db_exists ? 'Ready' : 'Empty'}</span>
        </div>
        
        <div className="status-item">
          📊 {status.total_chunks} chunks
        </div>
        
        <div className="status-item">
          📁 {status.pdfs_indexed} PDFs
        </div>
      </div>
      
      <button onClick={onRefresh} className="refresh-btn" title="Refresh status">
        🔄
      </button>
    </div>
  );
}

export default StatusBar;
