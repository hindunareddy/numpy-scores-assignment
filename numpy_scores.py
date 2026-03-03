import numpy as np

# ----------------------------
# Task 1 — Generate & Inspect
# ----------------------------

np.random.seed(42)

# Generate 5 students × 4 subjects (scores between 50 and 100 inclusive)
scores = np.random.randint(50, 101, size=(5, 4))

print("Scores:\n", scores)

# 3rd student in 2nd subject (indexing starts at 0)
print("\n3rd student, 2nd subject:", scores[2, 1])

# All scores of last 2 students
print("\nLast 2 students (all subjects):\n", scores[-2:])

# First 3 students, subjects 2 and 3 only
print("\nFirst 3 students, subjects 2 & 3:\n", scores[:3, 1:3])


# ----------------------------
# Task 2 — Broadcasting
# ----------------------------

# Column-wise mean (average per subject)
column_mean = np.round(scores.mean(axis=0), 2)
print("\nColumn-wise mean:", column_mean)

# Add curve using broadcasting
curve = np.array([5, 3, 7, 2])
curved_scores = scores + curve

# Ensure no score exceeds 100
curved_scores = np.clip(curved_scores, None, 100)

print("\nCurved scores:\n", curved_scores)

# Row-wise max (best subject per student)
row_max = curved_scores.max(axis=1)
print("\nRow-wise max (best score per student):", row_max)


# ----------------------------
# Task 3 — Normalize & Identify
# ----------------------------

# Min-max normalization per row
row_min = curved_scores.min(axis=1, keepdims=True)
row_max = curved_scores.max(axis=1, keepdims=True)

normalized = (curved_scores - row_min) / (row_max - row_min)

print("\nNormalized scores:\n", normalized)

# Find index of single highest value in normalized array
max_index = np.unravel_index(np.argmax(normalized), normalized.shape)
print("\nHighest normalized score at:")
print("Student index:", max_index[0])
print("Subject index:", max_index[1])

# Extract all scores strictly above 90
above_90 = curved_scores[curved_scores > 90]
print("\nScores strictly above 90:", above_90)