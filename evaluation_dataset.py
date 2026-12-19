
evaluation_dataset = [

    {
        "question": "Which technologies were used in the RAG AI Assistant project?",
        "ground_truth": "Python, Gemini API, Streamlit, FAISS, and embeddings.",
        "relevant_chunk_ids": [1, 2],
        "expected_answer": "The RAG AI Assistant was built using Python, Gemini API, Streamlit, FAISS, and embeddings."
    },

    {
        "question": "What are the educational qualifications?",
        "ground_truth": "B.Tech in Computer Science and Engineering (Artificial Intelligence) from Bennett University, with a CGPA of 8.01/10.",
        "relevant_chunk_ids": [1],
        "expected_answer": "The candidate is pursuing a B.Tech in Computer Science and Engineering (Artificial Intelligence) at Bennett University, with a CGPA of 8.01/10."
    },

    {
        "question": "Which technologies were used in the Lung Cancer Detection project?",
        "ground_truth": "Python, TensorFlow, Keras, VGG16, Deep Learning, and Image Processing.",
        "relevant_chunk_ids": [3],
        "expected_answer": "The Lung Cancer Detection project used Python, TensorFlow, Keras, VGG16, Deep Learning, and Image Processing."
    },

    {
        "question": "Which technologies were used in the AI Shopping Assistant?",
        "ground_truth": "Python, Streamlit, Pandas, and Scikit-learn.",
        "relevant_chunk_ids": [2],
        "expected_answer": "The AI Shopping Assistant used Python, Streamlit, Pandas, and Scikit-learn."
    }

]
