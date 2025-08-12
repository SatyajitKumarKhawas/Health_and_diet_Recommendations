from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import FileResponse, JSONResponse
import shutil
import os
from pathlib import Path
from dotenv import load_dotenv

# Import your modules
from voice_of_the_patient import record_audio, transcribe_audio
from brain_of_the_doctor import encode_image, analyze_image_with_query
from voice_of_the_doctor import text_to_speech_with_gtts, text_to_speech_with_elevenlabs

load_dotenv()

app = FastAPI()

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# ---------------------------
# Endpoint 1: Transcribe patient audio
# ---------------------------
@app.post("/transcribe_audio/")
async def transcribe_audio_endpoint(file: UploadFile = File(...)):
    filepath = UPLOAD_DIR / file.filename
    with open(filepath, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    transcription = transcribe_audio(str(filepath))
    return {"transcription": transcription}

# ---------------------------
# Endpoint 2: Analyze image
# ---------------------------
@app.post("/analyze_image/")
async def analyze_image_endpoint(
    file: UploadFile = File(...),
    query: str = Form("Is there something wrong with my face?")
):
    filepath = UPLOAD_DIR / file.filename
    with open(filepath, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    encoded_image = encode_image(str(filepath))
    result = analyze_image_with_query(query, "llama-3.2-90b-vision-preview", encoded_image)
    return {"analysis": result}

# ---------------------------
# Endpoint 3: Doctor speaks response
# ---------------------------
@app.post("/speak_response/")
async def speak_response_endpoint(
    text: str = Form(...),
    method: str = Form("gtts")  # "gtts" or "elevenlabs"
):
    output_path = UPLOAD_DIR / "doctor_voice.mp3"
    if method == "gtts":
        text_to_speech_with_gtts(text, str(output_path))
    else:
        text_to_speech_with_elevenlabs(text, str(output_path))
    return FileResponse(output_path, media_type="audio/mpeg")

# ---------------------------
# Endpoint 4: Full pipeline
# ---------------------------
@app.post("/full_pipeline/")
async def full_pipeline(
    audio_file: UploadFile = File(...),
    image_file: UploadFile = File(...),
    query: str = Form("Is there something wrong with my face?"),
    method: str = Form("gtts")
):
    # Step 1: Save and transcribe patient audio
    audio_path = UPLOAD_DIR / audio_file.filename
    with open(audio_path, "wb") as buffer:
        shutil.copyfileobj(audio_file.file, buffer)
    transcription = transcribe_audio(str(audio_path))

    # Step 2: Analyze image
    img_path = UPLOAD_DIR / image_file.filename
    with open(img_path, "wb") as buffer:
        shutil.copyfileobj(image_file.file, buffer)
    encoded_img = encode_image(str(img_path))
    analysis_result = analyze_image_with_query(query, "llama-3.2-90b-vision-preview", encoded_img)

    # Step 3: Convert doctor’s response to speech
    voice_output_path = UPLOAD_DIR / "doctor_voice_pipeline.mp3"
    if method == "gtts":
        text_to_speech_with_gtts(analysis_result, str(voice_output_path))
    else:
        text_to_speech_with_elevenlabs(analysis_result, str(voice_output_path))

    return JSONResponse({
        "patient_transcription": transcription,
        "doctor_analysis": analysis_result,
        "doctor_voice_file": str(voice_output_path)
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
