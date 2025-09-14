import customtkinter as ctk
import joblib
import preprocessing as pp

model = joblib.load("E:/Summer Internship Report/Code/Source Code/Pickle Files/model.pkl")
vectorizer = joblib.load("E:/Summer Internship Report/Code/Source Code/Pickle Files/tfidf_vectorizer.pkl")

emotions_mapper = {
    0: 'Hate', 1: 'Neutral', 2: 'Anger', 3: 'Love',
    4: 'Worry', 5: 'Relief', 6: 'Happiness', 7: 'Joy',
    8: 'Enthusiasm', 9: 'Sad', 10: 'Surprise', 11: 'Boredom'
}


def predict_emotion():
    user_text = entry.get()
    if not user_text.strip():
        result_label.configure(text="⚠ Please enter some text!")
        return
    
    cleaned_text = pp.to_lower_case(user_text)
    cleaned_text = pp.remove_punc(cleaned_text)
    cleaned_text = pp.remove_emojis(cleaned_text)
    cleaned_text = pp.remove_numbers(cleaned_text)
    cleaned_text = pp.remove_stop_words(cleaned_text)

    text_tfidf = vectorizer.transform([cleaned_text])
    prediction = model.predict(text_tfidf)[0]

    result_label.configure(text=f"Predicted Emotion: {emotions_mapper[prediction]}")


def clear_input():
    entry.delete(0, "end")
    result_label.configure(text="")


ctk.set_appearance_mode("dark")  
ctk.set_default_color_theme("blue")  

app = ctk.CTk()
app.title("Emotion Detector")
app.geometry("500x380")

title_label = ctk.CTkLabel(app, text="✨ Emotion Detection System ✨", font=("Arial", 20, "bold"))
title_label.pack(pady=20)

result_label = ctk.CTkLabel(app, text="", font=("Arial", 16))
result_label.pack(pady=15)

entry = ctk.CTkEntry(app, placeholder_text="Type a sentence here...", width=400, height=40, font=("Arial", 14))
entry.pack(pady=20)

button_frame = ctk.CTkFrame(app, fg_color="transparent")
button_frame.pack(pady=20)

predict_button = ctk.CTkButton(button_frame, text="🔮 Predict Emotion", command=predict_emotion, width=180, height=40)
predict_button.grid(row=0, column=0, padx=10)

clear_button = ctk.CTkButton(button_frame, text="🧹 Clear", command=clear_input, width=120, height=40, fg_color="gray30", hover_color="gray40")
clear_button.grid(row=0, column=1, padx=10)

app.mainloop()
