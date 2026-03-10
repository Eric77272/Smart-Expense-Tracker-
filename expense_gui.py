import pandas as pd
import tkinter as tk
from tkinter import messagebox
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import matplotlib.pyplot as plt

# -----------------------------
# Load and Train ML Model
# -----------------------------
data = pd.read_csv("data.csv")
data["transaction_text"] = data["transaction_text"].str.lower().str.strip()

X = data["transaction_text"]
y = data["category"]

vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    stop_words="english",
    max_features=5000
)

X_vectorized = vectorizer.fit_transform(X)

model = LinearSVC(class_weight="balanced")
model.fit(X_vectorized, y)

# -----------------------------
# Storage Variables
# -----------------------------
total_expense = 0
category_expenses = {}

# -----------------------------
# Update Category Display
# -----------------------------
def update_display():
    display_text = ""

    for category, expenses in category_expenses.items():
        display_text += f"{category}:\n"

        for amt in expenses:
            display_text += f"   ₹{amt}\n"

        display_text += f"   Total: ₹{round(sum(expenses),2)}\n\n"

    category_label.config(text=display_text)

# -----------------------------
# Add Expense
# -----------------------------
def add_expense():
    global total_expense, category_expenses

    text = desc_entry.get().lower().strip()
    amount = amount_entry.get().strip()

    if text == "" or amount == "":
        messagebox.showwarning("Warning", "Enter description and amount")
        return

    try:
        amount = float(amount)
    except:
        messagebox.showerror("Error", "Amount must be numeric")
        return

    vector = vectorizer.transform([text])
    prediction = model.predict(vector)[0]

    if prediction not in category_expenses:
        category_expenses[prediction] = []

    category_expenses[prediction].append(amount)
    total_expense += amount

    result_label.config(text=f"Added ₹{amount} to {prediction}")
    total_label.config(text=f"Total Expense: ₹{round(total_expense,2)}")

    update_display()

    desc_entry.delete(0, tk.END)
    amount_entry.delete(0, tk.END)

# -----------------------------
# Monthly Reset
# -----------------------------
def reset_month():
    global total_expense, category_expenses

    confirm = messagebox.askyesno(
        "Confirm Reset",
        "Are you sure you want to reset this month's expenses?"
    )

    if confirm:
        total_expense = 0
        category_expenses = {}
        total_label.config(text="Total Expense: ₹0")
        category_label.config(text="")
        result_label.config(text="Month Reset Successfully")

# -----------------------------
# Show Pie Chart
# -----------------------------
def show_pie_chart():
    if not category_expenses:
        messagebox.showinfo("No Data", "No expenses to display")
        return

    categories = []
    totals = []

    for category, expenses in category_expenses.items():
        categories.append(category)
        totals.append(sum(expenses))

    plt.figure()
    plt.pie(totals, labels=categories, autopct="%1.1f%%")
    plt.title("Category-wise Expense Distribution")
    plt.show()

# -----------------------------
# GUI
# -----------------------------
window = tk.Tk()
window.title("Smart Expense Tracker")   # Updated Title
window.geometry("600x600")
window.configure(bg="#f2f6fa")

tk.Label(window,
         text="Smart Expense Tracker",   # Updated Header
         font=("Arial", 16, "bold"),
         bg="#f2f6fa").pack(pady=10)

tk.Label(window, text="Expense Description:", bg="#f2f6fa").pack()
desc_entry = tk.Entry(window, width=40)
desc_entry.pack(pady=5)

tk.Label(window, text="Amount (₹):", bg="#f2f6fa").pack()
amount_entry = tk.Entry(window, width=20)
amount_entry.pack(pady=5)

tk.Button(window,
          text="Add Expense",
          command=add_expense,
          bg="#4CAF50",
          fg="white",
          width=20).pack(pady=8)

tk.Button(window,
          text="Monthly Reset",
          command=reset_month,
          bg="red",
          fg="white",
          width=20).pack(pady=5)

tk.Button(window,
          text="Show Pie Chart",
          command=show_pie_chart,
          bg="orange",
          fg="white",
          width=20).pack(pady=5)

result_label = tk.Label(window,
                        text="",
                        font=("Arial", 12, "bold"),
                        bg="#f2f6fa")
result_label.pack(pady=5)

total_label = tk.Label(window,
                       text="Total Expense: ₹0",
                       font=("Arial", 14, "bold"),
                       fg="blue",
                       bg="#f2f6fa")
total_label.pack(pady=10)

tk.Label(window,
         text="Category-wise Expense Details:",
         font=("Arial", 13, "bold"),
         bg="#f2f6fa").pack(pady=10)

category_label = tk.Label(window,
                          text="",
                          font=("Arial", 11),
                          justify="left",
                          bg="#f2f6fa")
category_label.pack()

window.mainloop()