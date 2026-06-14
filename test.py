import tkinter as tk
from tkinter import ttk, messagebox
import os, hashlib


USERS_FILE = "users.txt"
current_user = None


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def user_exists(email):
    if not os.path.exists(USERS_FILE):
        return False
    with open(USERS_FILE, "r") as f:
        return any(line.split()[0] == email for line in f)

def validate_user(email, password):
    if not os.path.exists(USERS_FILE):
        return False
    hashed = hash_password(password)
    with open(USERS_FILE, "r") as f:
        for line in f:
            e, p = line.strip().split()
            if e == email and p == hashed:
                return True
    return False

#MAIN APP#

def main_app():
    app = tk.Tk()
    app.title("PASSWORD MANAGER...")
    app.geometry("900x550")
    app.configure(bg="#0BDDCC")

    PASSWORD_FILE = f"passwords_{current_user}.txt"

    #TABLE STYLE#

    style = ttk.Style()
    style.theme_use("default")

    style.configure(
        "Treeview",
        background="#0BDDCC",
        foreground="#130276",
        rowheight=32,
        fieldbackground="#0BDDCC",
        font=("Segoe UI", 14)
    )

    style.configure(
        "Treeview.Heading",
        font=("Segoe UI", 16, "bold"),
        background="#0BDDCC",
        foreground="#130276"
    )

    style.map("Treeview",
              background=[("selected", "#0BDDCC")])

    #DATA#

    def load_passwords():
        table.delete(*table.get_children())
        if os.path.exists(PASSWORD_FILE):
            with open(PASSWORD_FILE, "r") as f:
                for index, line in enumerate(f):
                    u, p = line.strip().split()
                    tag = "evenrow" if index % 2 == 0 else "oddrow"
                    table.insert("", "end", values=(u, p), tags=(tag,))

    def add_password():
        u, p = entry_user.get(), entry_pass.get()
        if not u or not p:
            messagebox.showwarning("Error", "All fields required")
            return
        with open(PASSWORD_FILE, "a") as f:
            f.write(f"{u} {p}\n")
        entry_user.delete(0, tk.END)
        entry_pass.delete(0, tk.END)
        load_passwords()

    def delete_password():
        selected = table.focus()
        if not selected:
            return
        username = table.item(selected)["values"][0]
        rows = []
        if os.path.exists(PASSWORD_FILE):
            with open(PASSWORD_FILE, "r") as f:
                for line in f:
                    if not line.startswith(username + " "):
                        rows.append(line)
        with open(PASSWORD_FILE, "w") as f:
            f.writelines(rows)
        load_passwords()

    def logout():
        app.destroy()
        launch_login()

    def toggle_main_password():
        entry_pass.config(show="" if entry_pass.cget("show") == "*" else "*")

    #User Interface#

    header = tk.Frame(app, bg="#0BDDCC")
    header.pack(fill="x", padx=20, pady=10)

    tk.Label(
        header, text=f"Welcome, {current_user}",
        font=("Segoe UI", 20, "bold"),
        fg="#130276", bg="#0BDDCC"
    ).pack(side="left")

    ttk.Button(header, text="Logout 🚪", command=logout).pack(side="right")

    form = tk.Frame(app, bg="#0BDDCC", padx=20, pady=10)
    form.pack(fill="x")

    tk.Label(form, text="Username", fg="#130276", bg="#0BDDCC")\
        .grid(row=0, column=0, sticky="w")
    entry_user = ttk.Entry(form)
    entry_user.grid(row=0, column=1, padx=10, pady=10, sticky="ew")

    tk.Label(form, text="Password", fg="#130276", bg="#0BDDCC")\
        .grid(row=1, column=0, sticky="w")
    entry_pass = ttk.Entry(form, show="*")
    entry_pass.grid(row=1, column=1, padx=10, pady=10, sticky="ew")

    ttk.Button(form, text="Show", command=toggle_main_password)\
        .grid(row=1, column=2, padx=5)

    form.columnconfigure(1, weight=1)

    btns = tk.Frame(app, bg="#0BDDCC")
    btns.pack(pady=10)

    ttk.Button(btns, text="Add ➕", width=15, command=add_password)\
        .grid(row=0, column=0, padx=10)
    ttk.Button(btns, text="Delete ❌", width=15, command=delete_password)\
        .grid(row=0, column=1, padx=10)

    #TABLE#

    table_frame = tk.Frame(app, bg="#0BDDCC")
    table_frame.pack(fill="both", expand=True, padx=20, pady=15)

    table = ttk.Treeview(
        table_frame,
        columns=("Username", "Password"),
        show="headings"
    )

    table.heading("Username", text="USERNAME")
    table.heading("Password", text="PASSWORD")

    table.column("Username", anchor="center", width=350)
    table.column("Password", anchor="center", width=350)

    table.tag_configure("evenrow", background="#0BDDCC")
    table.tag_configure("oddrow", background="#0BDDCC")

    table.pack(fill="both", expand=True)

    load_passwords()
    app.mainloop()

#LOGIN WINDOW#

def launch_login():
    global login_window
    login_window = tk.Tk()
    login_window.title("Password Manager - Login")
    login_window.geometry("500x350")
    login_window.configure(bg="#0BDDCC")

    container = tk.Frame(login_window, bg="#0BDDCC", padx=30, pady=30)
    container.place(relx=0.5, rely=0.5, anchor="center")

    tk.Label(container, text="🔐 Password Manager",
             font=("Segoe UI", 22, "bold"),
             fg="#130276", bg="#0BDDCC").pack(pady=(0, 25))

    tk.Label(container, text="Email", fg="#130276", bg="#0BDDCC").pack(anchor="w")
    email_entry = ttk.Entry(container)
    email_entry.pack(fill="x", pady=(0, 15))

    tk.Label(container, text="Master Password", fg="#130276", bg="#0BDDCC").pack(anchor="w")
    pass_entry = ttk.Entry(container, show="*")
    pass_entry.pack(fill="x")

    def toggle_login_password():
        pass_entry.config(show="" if pass_entry.cget("show") == "*" else "*")

    ttk.Button(container, text="Show Password", command=toggle_login_password)\
        .pack(anchor="e", pady=5)

    def login():
        global current_user
        if validate_user(email_entry.get(), pass_entry.get()):
            current_user = email_entry.get()
            login_window.destroy()
            main_app()
        else:
            messagebox.showerror("Login Failed", "Invalid credentials")

    def register():
        email, pwd = email_entry.get(), pass_entry.get()
        if not email or not pwd:
            messagebox.showwarning("Error", "All fields required")
            return
        if user_exists(email):
            messagebox.showerror("Error", "User already exists...")
            return
        with open(USERS_FILE, "a") as f:
            f.write(f"{email} {hash_password(pwd)}\n")
        messagebox.showinfo("Success", "Account created! Please login.")

    btns = tk.Frame(container, bg="#0BDDCC")
    btns.pack(fill="x", pady=15)

    ttk.Button(btns, text="Login", command=login)\
        .pack(side="left", expand=True, fill="x", padx=5)
    ttk.Button(btns, text="Register", command=register)\
        .pack(side="right", expand=True, fill="x", padx=5)

    login_window.mainloop()

#START APP#

launch_login()