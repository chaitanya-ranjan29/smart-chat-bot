import { useState, useRef, useEffect } from 'react'
import ReactMarkdown from 'react-markdown'

export default function App() {
  const [messages, setMessages] = useState([{ role: 'bot', content: 'Hello! I am your local government assistant. Ask me anything about the uploaded documents.', sources: [] }])
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [showUpload, setShowUpload] = useState(false)
  const [file, setFile] = useState(null)
  const [uploadStatus, setUploadStatus] = useState('')
  const messagesEndRef = useRef(null)

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages])

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!input.trim() || isLoading) return

    const userMsg = input.trim()
    setInput('')
    setMessages(prev => [...prev, { role: 'user', content: userMsg }])
    setIsLoading(true)

    // Add empty bot message to append to
    setMessages(prev => [...prev, { role: 'bot', content: '', sources: [] }])

    try {
      const response = await fetch('http://localhost:8000/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          query: userMsg,
          history: messages.map(m => ({ role: m.role, content: m.content }))
        })
      })

      if (!response.body) throw new Error("No response body")

      const reader = response.body.getReader()
      const decoder = new TextDecoder('utf-8')
      let done = false

      while (!done) {
        const { value, done: readerDone } = await reader.read()
        done = readerDone
        if (value) {
          const chunk = decoder.decode(value, { stream: true })
          const lines = chunk.split('\n').filter(l => l.trim() !== '')
          
          for (const line of lines) {
            try {
              const data = JSON.parse(line)
              setMessages(prev => {
                const newMsgs = [...prev]
                const lastMsg = { ...newMsgs[newMsgs.length - 1] }
                
                if (data.token) {
                  lastMsg.content += data.token
                }
                if (data.sources && data.sources.length > 0) {
                  lastMsg.sources = data.sources
                }
                newMsgs[newMsgs.length - 1] = lastMsg
                return newMsgs
              })
            } catch (e) {
              console.error("Error parsing NDJSON line", line)
            }
          }
        }
      }
    } catch (error) {
      setMessages(prev => {
        const newMsgs = [...prev]
        newMsgs[newMsgs.length - 1].content = "Error: Could not connect to the local server."
        return newMsgs
      })
    } finally {
      setIsLoading(false)
    }
  }

  const handleUpload = async () => {
    if (!file) return
    setUploadStatus('Uploading and indexing...')
    
    const formData = new FormData()
    formData.append('file', file)

    try {
      const res = await fetch('http://localhost:8000/upload', {
        method: 'POST',
        body: formData
      })
      const data = await res.json()
      if (res.ok) {
        setUploadStatus(`Success! ${data.message}`)
        setTimeout(() => {
          setShowUpload(false)
          setUploadStatus('')
          setFile(null)
        }, 2000)
      } else {
        setUploadStatus(`Error: ${data.detail}`)
      }
    } catch (e) {
      setUploadStatus('Error: Could not connect to server.')
    }
  }

  return (
    <div className="app-container">
      <header>
        <h1>GovChat Local RAG</h1>
        <button className="upload-btn" onClick={() => setShowUpload(true)}>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="17 8 12 3 7 8"></polyline><line x1="12" y1="3" x2="12" y2="15"></line></svg>
          Upload PDF
        </button>
      </header>

      <div className="chat-window">
        {messages.map((msg, idx) => (
          <div key={idx} className={`message ${msg.role}`}>
            <div className="message-content">
              {msg.role === 'bot' && msg.content === '' ? (
                <div className="typing-indicator"><span></span><span></span><span></span></div>
              ) : (
                <ReactMarkdown>{msg.content}</ReactMarkdown>
              )}
            </div>
            {msg.sources && msg.sources.length > 0 && (
              <div className="sources-container">
                {msg.sources.map((s, i) => (
                  <span key={i} className="source-badge" title={`Page ${s.page}`}>
                    📄 {s.source} (p.{s.page})
                  </span>
                ))}
              </div>
            )}
          </div>
        ))}
        <div ref={messagesEndRef} />
      </div>

      <div className="input-area">
        <form onSubmit={handleSubmit} className="input-container">
          <input 
            type="text" 
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question about the documents..."
            disabled={isLoading}
          />
          <button type="submit" disabled={isLoading || !input.trim()}>
            Send
          </button>
        </form>
      </div>

      {showUpload && (
        <div className="upload-overlay">
          <div className="upload-modal">
            <h2>Upload Knowledge Base</h2>
            <p style={{marginBottom: '1rem', color: 'var(--text-secondary)', fontSize: '0.9rem'}}>
              Upload a standard PDF document to index it into the local vector database.
            </p>
            <input 
              type="file" 
              accept=".pdf" 
              onChange={(e) => setFile(e.target.files[0])} 
            />
            <div style={{marginBottom: '1rem', color: 'var(--primary-color)', fontSize: '0.9rem'}}>
              {uploadStatus}
            </div>
            <div className="modal-actions">
              <button className="btn-secondary" onClick={() => setShowUpload(false)}>Cancel</button>
              <button onClick={handleUpload} disabled={!file || uploadStatus.includes('Uploading')}>Upload & Index</button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
