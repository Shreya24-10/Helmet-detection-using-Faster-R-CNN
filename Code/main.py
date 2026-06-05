print("1. Train")
print("2. Test Image")
print("3. Real-time")

choice = input("Enter choice: ")

if choice == "1":
    import train
elif choice == "2":
    import detect
elif choice == "3":
    import real_time
else:
    ("Invalid choice")