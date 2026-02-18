import React, { useState, useEffect } from 'react';
import { apiClient } from '../api/client';
import './StatsPanel.css';

function StatsPanel() {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);

  const fetchStats = async () => {
    try {
      const response = await apiClient.getStats();
      setStats(response.data);
    } catch (error) {
      console.error('Failed to fetch stats:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleReset = async () => {
    if (window.confirm('Are you sure you want to reset all statistics?')) {
      try {
        await apiClient.resetStats();
        await fetchStats();
      } catch (error) {
        console.error('Failed to reset stats:', error);
        alert('Failed to reset statistics');
      }
    }
  };

  useEffect(() => {
    fetchStats();
    const interval = setInterval(fetchStats, 5000); // Refresh every 5s
    return () => clearInterval(interval);
  }, []);

  const formatDate = (isoString) => {
    if (!isoString) return 'N/A';
    const date = new Date(isoString);
    return date.toLocaleString('en-US', {
      timeZone: 'America/New_York',
      month: 'short',
      day: 'numeric',
      year: 'numeric',
      hour: 'numeric',
      minute: '2-digit',
      second: '2-digit',
      hour12: true,
      timeZoneName: 'short'
    });
  };

  if (loading) {
    return (
      <div className="stats-panel">
        <div className="stats-loading">Loading stats...</div>
      </div>
    );
  }

  return (
    <div className="stats-panel">
      <div className="stats-header">
        <h3>📊 Chat Statistics</h3>
        <button onClick={handleReset} className="reset-btn" title="Reset statistics">
          🔄
        </button>
      </div>

      <div className="stats-content">
        <div className="stat-item">
          <div className="stat-label">Total Queries</div>
          <div className="stat-value">{stats?.total_queries || 0}</div>
        </div>

        <div className="stat-item">
          <div className="stat-label">Avg Response Time</div>
          <div className="stat-value">
            {stats?.avg_response_time ? `${stats.avg_response_time}s` : 'N/A'}
          </div>
        </div>

        <div className="stat-item">
          <div className="stat-label">Total Response Time</div>
          <div className="stat-value">
            {stats?.total_response_time ? `${stats.total_response_time.toFixed(1)}s` : 'N/A'}
          </div>
        </div>

        <div className="stat-divider"></div>

        <div className="stat-item">
          <div className="stat-label">Input Tokens</div>
          <div className="stat-value">{stats?.total_input_tokens || 0}</div>
        </div>

        <div className="stat-item">
          <div className="stat-label">Output Tokens</div>
          <div className="stat-value">{stats?.total_output_tokens || 0}</div>
        </div>

        <div className="stat-item">
          <div className="stat-label">Total Tokens</div>
          <div className="stat-value">{stats?.total_tokens || 0}</div>
        </div>

        <div className="stat-divider"></div>

        <div className="stat-item">
          <div className="stat-label">Session Started</div>
          <div className="stat-value-small">
            {formatDate(stats?.session_start)}
          </div>
        </div>

        <div className="stat-item">
          <div className="stat-label">Session Duration</div>
          <div className="stat-value">
            {stats?.session_duration || 'N/A'}
          </div>
        </div>

        <div className="stat-item">
          <div className="stat-label">Last Query</div>
          <div className="stat-value-small">
            {stats?.last_query_time ? formatDate(stats.last_query_time) : 'N/A'}
          </div>
        </div>
      </div>
    </div>
  );
}

export default StatsPanel;
