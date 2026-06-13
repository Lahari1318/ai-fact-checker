


# Vaarthaf News Classifier

## Overview
This project is a news classification system that detects fake news. It consists of a FastAPI backend server and a simple frontend web interface.

## Backend
The backend is implemented using FastAPI and provides API endpoints to classify news text or URLs.

### Running the Backend Server
1. Open a terminal.
2. Navigate to the backend directory:
   ```
   cd vaarthaf-main/vaarta-web-main/vaarthaLatest/backend
   ```
3. Run the FastAPI server using uvicorn:
   ```
   uvicorn main:app --host localhost --port 3000 --reload
   ```
4. The backend server will be available at `http://localhost:3000`.

## Frontend
The frontend is a static website that interacts with the backend API.

### Opening the Frontend Site
1. Open the file `vaarthaf-main/vaarta-web-main/vaarthaLatest/frontend/index.html` in a web browser.
2. Use the interface to paste news text and click "Analyze" to classify the news.

## Notes
- Ensure the backend server is running before using the frontend site.
- The frontend communicates with the backend API at `http://localhost:3000`.

## Troubleshooting
- If you encounter CORS issues, verify that the backend allows requests from the frontend origin.
- Check the backend server logs for any errors during classification.
