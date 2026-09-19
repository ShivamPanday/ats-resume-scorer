"""
training_corpus.py
--------------------
A seed corpus of realistic job-description / resume-style sentences,
spanning the skill categories in skills_data.py. This gets auto-labeled
(via string matching against the skill ontology) to produce training
examples for the custom NER model — see generate_training_data.py.

To improve the model further, add more sentences here — the more varied
and realistic the phrasing, the better the trained model generalizes
beyond exact skill-string matches.
"""

CORPUS = [
    "We are looking for a candidate skilled in Python and machine learning.",
    "Experience with deep learning frameworks such as TensorFlow and PyTorch is required.",
    "The ideal candidate has strong knowledge of natural language processing and NLP pipelines.",
    "Proficiency in SQL and data analysis is a must for this role.",
    "Familiarity with computer vision and OpenCV is a plus.",
    "Hands-on experience building and deploying machine learning models in production.",
    "Strong understanding of statistical analysis and statistical modeling techniques.",
    "Experience with cloud platforms like AWS, Azure, or GCP is preferred.",
    "Knowledge of Docker and Kubernetes for containerized deployments.",
    "Excellent communication and teamwork skills are essential.",
    "The candidate should be comfortable working with Git and GitHub for version control.",
    "Experience with data visualization tools such as Tableau and Power BI.",
    "Strong problem-solving skills and the ability to work independently.",
    "Familiarity with REST APIs and building scalable backend services using Flask or FastAPI.",
    "Experience with pandas and numpy for data manipulation and analysis.",
    "Knowledge of generative AI, large language models, and prompt engineering.",
    "Understanding of the Model Context Protocol and agentic AI systems is a strong plus.",
    "Experience building RAG pipelines using LangChain and vector databases.",
    "Proficiency in scikit-learn for building classical machine learning models.",
    "Experience with time series forecasting and demand prediction models.",
    "Strong background in feature engineering and model deployment using MLOps practices.",
    "Familiarity with MongoDB, PostgreSQL, or other relational and NoSQL databases.",
    "Experience with Apache Spark and Hadoop for big data processing.",
    "Knowledge of Airflow for orchestrating data pipelines and ETL workflows.",
    "The role requires strong leadership and critical thinking abilities.",
    "Experience deploying Streamlit or React-based applications for internal tools.",
    "Candidate must have solid experience in Java and object-oriented programming.",
    "Familiarity with reinforcement learning and neural network architectures.",
    "Experience with CI/CD pipelines and automated testing frameworks.",
    "Strong Excel skills combined with data modeling experience preferred.",
    "The candidate should demonstrate adaptability and time management in a fast-paced environment.",
    "Experience training and fine-tuning transformer models using Huggingface.",
    "Working knowledge of C++ or C# for performance-critical applications.",
    "Experience with recommendation systems and personalization algorithms.",
    "Strong data engineering background with hands-on ETL pipeline development.",
    "Built and deployed a machine learning model using Python and scikit-learn.",
    "Developed a deep learning based image classifier using TensorFlow and Keras.",
    "Implemented an NLP pipeline for sentiment analysis using spaCy and NLTK.",
    "Created interactive dashboards using Power BI and Tableau for business reporting.",
    "Designed and deployed a REST API using Flask for a machine learning model.",
    "Worked on a computer vision project using OpenCV for object detection.",
    "Collaborated with cross-functional teams demonstrating strong communication skills.",
    "Automated data pipelines using Airflow, improving processing efficiency by 40%.",
    "Built a RAG-based chatbot using LangChain, FAISS, and a large language model.",
    "Applied statistical modeling techniques to forecast sales trends accurately.",
    "Managed version control using Git and collaborated via GitHub pull requests.",
    "Containerized applications using Docker and orchestrated deployments with Kubernetes.",
    "Led a small team demonstrating strong leadership and problem-solving skills.",
    "Optimized SQL queries improving database performance significantly.",
    "Experience deploying models to AWS SageMaker and monitoring performance in production.",
]
