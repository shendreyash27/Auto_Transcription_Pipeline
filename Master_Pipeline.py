import os
import gc
import time
import torch
from datetime import datetime  
from faster_whisper import WhisperModel
from google import genai
from tqdm import tqdm

# 1. Bypass limits
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# =====================================================================
# 2. Configuration & API Key Pool
# =====================================================================
# Paste your main key and all office spare keys into this list
api_keys = [
    "PASTE_YOUR_FIRST_API_KEY_HERE",        # Key 1 (Account 1)
    "PASTE_YOUR_SECOND_API_KEY_HERE",       # Key 2 (Account 2)
    "PASTE_YOUR_THIRD_API_KEY_HERE"         # Key 3 (Account 3)
]

current_key_index = 0
client = genai.Client(api_key=api_keys[current_key_index])
# =====================================================================
# 3. THE COURSE TO-DO LIST (Add as many courses here as you want!)
# =====================================================================
courses = [
    {
        "name": "Upanishad 1",
        "audio_folder": r"H:\Bhishma Graphy\Upanishad 1\Only Audio",
        "transcripts_folder": r"H:\Bhishma Graphy\Upanishad 1\Upanishad 1 Transcripts",
        "titles_folder": r"H:\Bhishma Graphy\Upanishad 1\Upanishad 1 Generated Titles",
        "whisper_prompt": "यह उपनिषदों, उनके केंद्रीय विषय, और ईश, कठ, तथा केन उपनिषद पर एक शैक्षणिक व्याख्यान है। इसमें शुद्ध हिंदी, अंग्रेजी के तकनीकी शब्द, और संस्कृत के श्लोक शामिल हैं। Upanishad, Isha, Katha, Kena, Ishavasya, Nachiketa, Yama, Brahman, Atman, Shruti, Shloka, Vidya, Avidya, Shreyas, Preyas."
    }, 
    {
        "name": "Certificate Course Vimanshastra",
        "audio_folder": r"H:\Bhishma Graphy\Certificate Course VimanShastra\Audio",
        "transcripts_folder": r"H:\Bhishma Graphy\Certificate Course VimanShastra\Vimanshastra Transcripts",
        "titles_folder": r"H:\Bhishma Graphy\Certificate Course VimanShastra\Vimanshastra Generated Titles",
        "whisper_prompt": "यह प्राचीन भारतीय वैमानिक शास्त्र, विमान विद्या और एयरोडायनामिक्स पर एक शैक्षणिक व्याख्यान है। इसमें शुद्ध हिंदी, अंग्रेजी के तकनीकी शब्द, और संस्कृत के श्लोक शामिल हैं। Vaimanika Shastra, Vimana, Bharadwaja, Shakuna, Sundara, Rukma, Tripura, Yantra, Darpana, Loha, Aerodynamics, Aeronautics."
    }
]

# 4. Load the GPU AI (Whisper Large-v3)
print("--- Loading LARGE-V3 Model onto RTX 4060 Ti ---")
model = WhisperModel("large-v3", device="cuda", compute_type="float16")

# =====================================================================
# 5. THE GRAND MULTI-COURSE LOOP
# =====================================================================
for course in courses:
    print(f"\n" + "★"*60)
    print(f"🌟 STARTING NEW COURSE BATCH: {course['name']}")
    print("★"*60)

    # Ensure folders exist
    os.makedirs(course["transcripts_folder"], exist_ok=True)
    os.makedirs(course["titles_folder"], exist_ok=True)

    # Find audio files
    if not os.path.exists(course["audio_folder"]):
        print(f"⚠️ ERROR: Folder not found -> {course['audio_folder']}. Skipping course.")
        continue

    audio_files = [f for f in os.listdir(course["audio_folder"]) if f.endswith(".wav")]
    print(f"\n--- Found {len(audio_files)} audio files for {course['name']} ---")

    for filename in audio_files:
        clean_name = filename.replace(".wav", "")
        audio_path = os.path.join(course["audio_folder"], filename)
        transcript_path = os.path.join(course["transcripts_folder"], f"{clean_name}_transcript.txt")
        titles_path = os.path.join(course["titles_folder"], f"{clean_name}_Titles.txt")

        # Smart Skip
        if os.path.exists(titles_path):
            print(f"\n⏭️ Skipping {clean_name} - Already fully processed.")
            continue

        print(f"\n" + "="*50)
        print(f"🚀 PROCESSING: {clean_name}")
        
        # --- STEP A: TRANSCRIBE ---
        if not os.path.exists(transcript_path):
            print("🎙️ Phase 1: Transcribing Audio...")
            segments, info = model.transcribe(
                audio_path, beam_size=5, language="hi", initial_prompt=course["whisper_prompt"],
                temperature=[0.0, 0.2, 0.4, 0.6, 0.8], vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500), condition_on_previous_text=False,
                no_speech_threshold=0.6, log_prob_threshold=-1.0, compression_ratio_threshold=2.4
            )
            
            with open(transcript_path, "w", encoding="utf-8") as f, \
                 tqdm(total=round(info.duration), unit="s", desc="Progress", colour="green") as pbar:
                previous_end = 0
                for segment in segments:
                    f.write(f"[{segment.start:.1f}s -> {segment.end:.1f}s] {segment.text}\n")
                    pbar.update(round(segment.end - previous_end))
                    previous_end = segment.end
                    gc.collect() # Keep GPU cold
            
            # Capture and print transcription complete timestamp
            tx_done_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"⏰ Transcription complete at: {tx_done_time}")
        else:
            print("✅ Phase 1: Transcript already exists, loading it...")

      # --- STEP B: GENERATE TITLES (With Smart Key Rotation & Retries) ---
        print("🧠 Phase 2: Generating Graphy Titles...")
        with open(transcript_path, "r", encoding="utf-8") as file:
            transcript_text = file.read()

        gemini_prompt = f"""
        Act as an expert academic course creator for Team Bhishma IKS. 
        Analyze this transcript and generate an output EXACTLY matching the markdown structure below. No filler.

        ### REQUIRED OUTPUT FORMAT ###
        **1. Title Options**
        Option 1 – Clear & Academic: "[Title]"
        Option 2 – Engaging & Descriptive: "[Title]"
        Option 3 – Simple & Direct: "[Title]"
        Option 4 – Curiosity-driven & Evocative: "[Title]"
        Option 5 – Sanskrit-flavored & Evocative: "[Title]"
        Option 6 – Course-style: "Lecture: [Title]"

        **2. Selection Recommendation & Justification**
        [Write a professional, 2-paragraph recommendation advocating for Option 2 and Option 4.]

        **3. Lecture Summary for Description**
        [Provide a crisp, 2-sentence summary of the lecture's core concepts.]
        ### END FORMAT ###

        Transcript:
        {transcript_text}
        """
        
        max_retries = 3
        attempt = 0
        success = False
        
        while attempt < max_retries and not success:
            try:
                # Execute API request using the active client
                response = client.models.generate_content(model='gemini-2.5-flash', contents=gemini_prompt)
                
                title_done_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with open(titles_path, "w", encoding="utf-8") as out_file:
                    out_file.write(f"--- Metadata ---\nGenerated on: {title_done_time}\nAPI Key Index Used: {current_key_index}\n----------------\n\n")
                    out_file.write(response.text)
                
                print(f"✅ Phase 2: Titles saved successfully! [Completed at: {title_done_time}]")
                success = True
                
            except Exception as e:
                error_msg = str(e).lower()
                
                # CASE 1: Hard Daily Quota Exhaustion (Swap Keys)
                if "exhausted" in error_msg or "quota" in error_msg:
                    print(f"\n🛑 API Key #{current_key_index + 1} has hit its daily limit!")
                    current_key_index += 1  # Move to next index
                    
                    if current_key_index >= len(api_keys):
                        print("🚨 ALL API KEYS IN YOUR POOL HAVE BEEN EXHAUSTED! Halting pipeline title operations.")
                        break
                        
                    # Re-initialize the client with the fresh key
                    print(f"🔑 Activating Office Spare Key #{current_key_index + 1}...")
                    client = genai.Client(api_key=api_keys[current_key_index])
                    print("🔄 Retrying current file immediately with the new account...")
                    time.sleep(2)  # Short safety breather
                    continue       # Re-run the try block immediately without wasting an 'attempt' count
                
                # CASE 2: Temporary Overload (429 Rate Limit / 503 Busy)
                elif "503" in error_msg or "429" in error_msg:
                    attempt += 1
                    print(f"⚠️ Gemini is temporarily busy (Attempt {attempt}/{max_retries}). Retrying in 30 seconds...")
                    time.sleep(30)
                    
                # CASE 3: Completely Unrelated Error
                else:
                    print(f"❌ Critical Error: {e}")
                    break
        
        if not success:
            print(f"❌ Failed to generate titles for {clean_name}. Moving to next item in queue.")

        # Hard 180-second cooldown between files to maintain baseline API health
        time.sleep(180)

# =====================================================================
# 6. ALL BATCHES COMPLETE - FINAL SHUTDOWN (0 Indentation)
# =====================================================================
print("\n" + "★"*60)
print("🏆 GRAND BATCH PIPELINE COMPLETE! All courses processed.")
print("💻 Initiating Auto-Shutdown in 60 seconds...")
print("★"*60)

# Trigger Windows Shutdown (60 second countdown)
os.system("shutdown /s /t 60")