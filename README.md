# Chat With PDFs - Streamlit Application

This is a Streamlit-based application that allows users to upload multiple PDF files, process the documents, and interact with their content via chat sessions. Each chat session supports renaming, maintains conversation history, and displays avatars for user and assistant messages.

## Features

- Upload multiple PDF files per chat session.
- Process PDFs to extract text, chunk, and embed for semantic search.
- Multiple chat sessions managed via sidebar with renaming capability.
- Chat messages are displayed with avatars, user messages on the right and assistant messages on the left.
- Easy to extend with your custom NLP or LLM models.

## Installation
1. Clone the repository or download the project files.
2. Create and activate a Python virtual environment (recommended):
`python -m venv venv`
Windows : `venv\Scripts\activate` ,
MacOS/Linux : `source venv/bin/activate`
3. Install the required packages: `pip install -r requirements.txt`

## Running the Application
To start the Streamlit app, run the following command in your project directory: `streamlit run App.py`
This will open a local web server and provide a URL, usually `http://localhost:8501`, to access the app in your browser.

## Usage
- Use the sidebar to create or rename chat sessions.
- Upload one or more PDF files per chat session.
- Ask questions related to the uploaded PDFs and receive responses.
- Your chat history is preserved across sessions.

## Requirements
- Python 3.8+
- See `requirements.txt` for full dependency list.


Feel free to customize or extend this app as needed.

