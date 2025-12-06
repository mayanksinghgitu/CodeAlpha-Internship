import glob
import numpy as np
from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint

notes = []

for file in glob.glob("midi_songs/*.mid"):
    print("Loading:", file)
    midi = converter.parse(file)
    parts = instrument.partitionByInstrument(midi)
    elements = parts.parts[0].recurse() if parts else midi.flat.notes

    for element in elements:
        if isinstance(element, note.Note):
            notes.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            notes.append('.'.join(str(n) for n in element.normalOrder))

print("Total notes found:", len(notes))

if len(notes) == 0:
    raise RuntimeError(
        "No notes found. Make sure the folder 'midi_songs' exists and contains .mid files, "
        "and that you're running the script from the correct directory."
    )

pitchnames = sorted(set(notes))
note_to_int = dict((note, number) for number, note in enumerate(pitchnames))

sequence_length = 50  # you can keep 100 if you have enough data
network_input = []
network_output = []

for i in range(0, len(notes) - sequence_length):
    seq_in = notes[i:i + sequence_length]
    seq_out = notes[i + sequence_length]
    network_input.append([note_to_int[ch] for ch in seq_in])
    network_output.append(note_to_int[seq_out])

n_patterns = len(network_input)
n_vocab = len(pitchnames)

print("Number of patterns:", n_patterns)
print("Vocabulary size:", n_vocab)

if n_patterns == 0:
    raise RuntimeError(
        "Not enough data to create sequences.\n"
        f"Notes found: {len(notes)}, sequence_length: {sequence_length}.\n"
        f"You need at least {sequence_length + 1} notes.\n"
        "=> Either add more MIDI files or reduce sequence_length."
    )

network_input = np.reshape(network_input, (n_patterns, sequence_length, 1)) / float(n_vocab)
network_output = to_categorical(network_output, num_classes=n_vocab)

model = Sequential()
model.add(LSTM(256, input_shape=(network_input.shape[1], network_input.shape[2]), return_sequences=True))
model.add(Dropout(0.3))
model.add(LSTM(256))
model.add(Dropout(0.3))
model.add(Dense(256, activation='relu'))
model.add(Dense(n_vocab, activation='softmax'))
model.compile(loss='categorical_crossentropy', optimizer='adam')

checkpoint = ModelCheckpoint("model.hdf5", monitor='loss', save_best_only=True)
model.fit(network_input, network_output, epochs=50, batch_size=64, callbacks=[checkpoint])

int_to_note = dict((number, note) for number, note in enumerate(pitchnames))

start = np.random.randint(0, len(network_input) - 1)
pattern = network_input[start].flatten().tolist()

prediction_output = []

for _ in range(300):
    X = np.reshape(pattern, (1, len(pattern), 1)) / float(n_vocab)
    prediction = model.predict(X, verbose=0)
    index = np.argmax(prediction)
    result = int_to_note[index]
    prediction_output.append(result)
    pattern.append(index)
    pattern = pattern[1:]

output_notes = []

for pattern in prediction_output:
    if '.' in pattern:
        notes_in_chord = pattern.split('.')
        chord_notes = [note.Note(int(n)) for n in notes_in_chord]
        new_chord = chord.Chord(chord_notes)
        output_notes.append(new_chord)
    else:
        new_note = note.Note(pattern)
        output_notes.append(new_note)

midi_stream = stream.Stream(output_notes)
midi_stream.write('midi', fp='output.mid')
