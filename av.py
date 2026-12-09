total_user=int(input("enter the total number of users:"))
i=1
while i<= total_users:
    print("\n enter details for user",i)
    name=input("enter name:")
    marks=float(input("enter marks:"))
    if marks>=90:
        grade="A"
    elif marks>=80:
        grade="B"
    elif marks>=70:
        grade="C"
    elif marks>=60:
        grade="D"
    else:
         grade="E"
     print("name:"  ,name)
     print("marks:",marks)
     print("grade:",grade)
    
