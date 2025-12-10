# 🤖 RAG Chatbot - Machine Learning Assistant

A Retrieval-Augmented Generation (RAG) chatbot designed to help beginners learn Machine Learning concepts through an interactive Q&A interface.

## 🌟 Features

- **Document Upload**: Upload `.txt` files containing ML/DL knowledge
- **Smart Retrieval**: FAISS-powered vector search for relevant context
- **Beginner-Friendly**: Explanations adapted for newcomers to ML
- **Interactive Chat**: Real-time Q&A with source document references
- **Persistent Storage**: Automatic saving of uploaded documents and embeddings

## 🏗️ Architecture

The system follows a 5-stage RAG pipeline:

1. **Data Ingestion** → Upload `.txt` files
2. **Chunking** → Smart text splitting with overlap
3. **Embedding** → Vectorization using Sentence-Transformers
4. **Storage** → FAISS index for fast similarity search
5. **Generation** → GPT-OSS-20B for contextual responses

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Embeddings**: Sentence-Transformers (`all-MiniLM-L6-v2`)
- **Vector Search**: FAISS (Facebook AI Similarity Search)
- **LLM**: GPT-OSS-20B (via OpenRouter API)
- **Language**: Python 3.8+

## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/rag-ml-chatbot.git
cd rag-ml-chatbot
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your API key:
   - Get a free API key from [OpenRouter](https://openrouter.ai/)
   - Replace the `API_KEY` in the code with your key (or use environment variables)

## 🚀 Usage

1. Start the application:
```bash
streamlit run app.py
```

2. Open your browser at `http://localhost:8501`

3. Upload `.txt` files containing ML concepts via the sidebar

4. Ask questions about Machine Learning!

## 📁 Project Structure

```
rag-ml-chatbot/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── faiss_index.bin       # FAISS vector index (auto-generated)
├── chunks_data.json      # Stored text chunks (auto-generated)
└── README.md             # This file
```

## 💡 Example Questions

- "What is supervised learning?"
- "Explain linear regression to me"
- "What's the difference between overfitting and underfitting?"
- "How does a neural network work?"

## 🔧 Configuration

Key parameters you can adjust in `app.py`:

- `chunk_size`: Size of text chunks (default: 100)
- `overlap`: Overlap between chunks (default: 50)
- `k`: Number of documents to retrieve (default: 3)
- `dimension`: Embedding dimension (384 for all-MiniLM-L6-v2)

## 📊 System Metrics

- **Vector Dimension**: 384
- **Response Time**: ~2-3 seconds per query
- **FAISS Search**: <100ms for 10,000 vectors
- **Model**: GPT-OSS-20B (20B parameters)

## 🤝 Contributing

Contributions are welcome! Feel free to:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## ⚠️ Limitations

- No conversational memory (each question is independent)
- Requires internet connection for LLM API calls
- Currently supports only `.txt` files

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Powered by [Sentence-Transformers](https://www.sbert.net/)
- Vector search by [FAISS](https://github.com/facebookresearch/faiss)
- LLM via [OpenRouter](https://openrouter.ai/)

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Note**: Remember to keep your API key secure and never commit it to version control!