import os
import pathlib
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import sounddevice as sd


# 1. CONFIGURATION & DATASET PREP

DATASET_PATH = 'data/speech_commands_v0.02'
data_dir = pathlib.Path(DATASET_PATH)

# Ensure data exists (Auto-download if missing)
if not data_dir.exists():
    print("Downloading dataset...")
    tf.keras.utils.get_file(
        'speech_commands_v0.02.tar.gz',
        origin="http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
        extract=True,
        cache_dir='.', cache_subdir='data/speech_commands_v0.02'
    )

WANTED_WORDS = ['up', 'down', 'left', 'right', 'on', 'off']
print(f"Target Words: {WANTED_WORDS}")

# Collect file paths
filenames = []
labels = []
for label in WANTED_WORDS:
    dir_path = data_dir / label
    if dir_path.exists():
        files = list(dir_path.glob('*.wav'))
        filenames.extend([str(f) for f in files])
        labels.extend([label] * len(files))

# Check if data was found
if not filenames:
    raise RuntimeError("No files found. Please check dataset path.")

filenames = np.array(filenames)
labels = np.array(labels)

# Shuffle and Split
perm = np.random.permutation(len(filenames))
filenames = filenames[perm]
labels = labels[perm]

train_size = int(0.8 * len(filenames))
train_files = filenames[:train_size]
train_labels = labels[:train_size]
val_files = filenames[train_size:]
val_labels = labels[train_size:]

# Mappings
label_to_index = {l: i for i, l in enumerate(WANTED_WORDS)}
index_to_label = {i: l for i, l in enumerate(WANTED_WORDS)}


# 2. MFCC PROCESSING ENGINE

def get_spectrogram_and_mfcc(audio_tensor):
 
    # 1. STFT
    stft = tf.signal.stft(audio_tensor, frame_length=255, frame_step=128)
    spectrogram = tf.abs(stft)
    
    # 2. Mel-Scaling
    num_spectrogram_bins = stft.shape[-1]
    lower_edge_hertz, upper_edge_hertz, num_mel_bins = 80.0, 7600.0, 40
    linear_to_mel_weight_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins, num_spectrogram_bins, 16000, lower_edge_hertz, upper_edge_hertz)
    
    mel_spectrograms = tf.tensordot(spectrogram, linear_to_mel_weight_matrix, 1)
    
    # 3. Log & MFCC
    log_mel_spectrograms = tf.math.log(mel_spectrograms + 1e-6)
    mfccs = tf.signal.mfccs_from_log_mel_spectrograms(log_mel_spectrograms)
    
    # Add Channel Dimension
    return mfccs[..., tf.newaxis]

def preprocess_file(file_path):
    """Reads a file from disk and applies MFCC processing"""
    audio_binary = tf.io.read_file(file_path)
    audio, _ = tf.audio.decode_wav(audio_binary)
    audio = tf.squeeze(audio, axis=-1)
    
    
    input_len = 16000
    if tf.shape(audio)[0] < input_len:
        padding = tf.zeros([input_len - tf.shape(audio)[0]], dtype=tf.float32)
        audio = tf.concat([audio, padding], 0)
    else:
        audio = audio[:input_len]
        
    return get_spectrogram_and_mfcc(audio)

# Create Datasets
def make_ds(files, labels_txt):
    label_ids = [label_to_index[l] for l in labels_txt]
    ds = tf.data.Dataset.from_tensor_slices((files, label_ids))
    ds = ds.map(lambda x, y: (preprocess_file(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(64).cache().prefetch(tf.data.AUTOTUNE)

train_ds = make_ds(train_files, train_labels)
val_ds = make_ds(val_files, val_labels)

# Get input shape
for example_mfcc, _ in train_ds.take(1):
    input_shape = example_mfcc.shape[1:]

# 3. TINY CNN MODEL

model = models.Sequential([
    layers.Input(shape=input_shape),
    layers.Resizing(32, 32),
    layers.Normalization(),
    
    layers.Conv2D(32, 3, activation='relu', padding='same'),
    layers.MaxPooling2D(),
    
    # TinyCNN Optimization: Separable Convs
    layers.SeparableConv2D(64, 3, activation='relu', padding='same'),
    layers.MaxPooling2D(),
    layers.SeparableConv2D(128, 3, activation='relu', padding='same'),
    layers.MaxPooling2D(),
    
    layers.Dropout(0.2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(len(WANTED_WORDS))
])

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

print("Starting Training...")
model.fit(train_ds, validation_data=val_ds, epochs=8, callbacks=[tf.keras.callbacks.EarlyStopping(patience=2)])

# 4. REAL-TIME INFERENCE ENGINE

unique_responses = {
    "on":    ">> Powering ON",
    "off":   ">> Powering OFF",
    "left":  ">> Turning LEFT.",
    "right": ">> Turning RIGHT.",
    "up":    ">> Going UP.",
    "down":  ">> Going DOWN."
}

def predict_live_audio(audio_buffer):
    # Convert numpy float32 to Tensor
    tensor_audio = tf.convert_to_tensor(audio_buffer, dtype=tf.float32)
    
    # Compute MFCC
    mfcc_input = get_spectrogram_and_mfcc(tensor_audio)
    mfcc_input = tf.expand_dims(mfcc_input, 0) # Add batch dimension
    
    # Predict
    prediction = model.predict(mfcc_input, verbose=0)
    scores = tf.nn.softmax(prediction[0])
    max_score_idx = np.argmax(scores)
    confidence = np.max(scores)
    
    return index_to_label[max_score_idx], confidence

def run_live_listener():
    SAMPLE_RATE = 16000
    DURATION = 1.0 # seconds
    SILENCE_LIMIT = 5.0

    print("\n" + "="*40)
    print("      LIVE LISTENING ACTIVATED      ")
    print("   Speak: ON, OFF, LEFT, RIGHT, UP, DOWN")
    print("      Press Ctrl+C to Stop. The Program will stop if no sound is detected for 3 secs.")
    print("="*40 + "\n")
    silence_duration = 0.0 # Track silence time
    
    try:
        while True:
            print("Listening...", end="\r")
            
            # Record Audio
            audio_buffer = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
            sd.wait() 
            audio_buffer = audio_buffer.squeeze()
            
            # Voice Activity Detection (VAD)
            volume = np.linalg.norm(audio_buffer) * 1.5
            
            # --- SILENCE TIMEOUT LOGIC ---
            if volume < 2.0:
                silence_duration += DURATION
                print(f"Creating Silence... ({silence_duration:.0f}s / {SILENCE_LIMIT}s)    ", end="\r")
                
                if silence_duration >= SILENCE_LIMIT:
                    print("\n" + "="*40)
                    print(" EXECUTION STOPPED: No sound detected for 5 seconds.")
                    print("="*40)
                    break
                continue
            else:
                silence_duration = 0.0 

            # Run Inference
            word, confidence = predict_live_audio(audio_buffer)
            
            # Threshold to avoid random guessing
            if confidence > 0.85:
                print(f"\n DETECTED: {word.upper()} ({confidence*100:.1f}%)")
                print(f"{unique_responses[word]}")
                print("-" * 30)
            else:
                
                pass
                
    except KeyboardInterrupt:
        print("\n\n  EXECUTION STOPPED. Ctrl+c pressed.")

# Start the listener
run_live_listener()