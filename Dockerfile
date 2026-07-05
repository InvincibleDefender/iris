# A small, official Python image. "slim" keeps the image lean.
FROM python:3.12-slim

# All app files live in /app inside the container.
WORKDIR /app

# Install dependencies FIRST (before copying the rest of the code). Docker caches
# this layer, so as long as requirements.txt doesn't change, rebuilds skip the
# slow re-install even when you edit train.py / predict.py.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now copy the application code into the image.
COPY . .

# By default, running the container trains the model and prints the results.
# To predict instead, override the command at run time, e.g.:
#     docker run iris python predict.py 6.0 2.7 5.1 1.6
CMD ["python", "train.py"]
