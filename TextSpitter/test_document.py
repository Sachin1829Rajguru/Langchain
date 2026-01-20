from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
text="""
# QuickStay

**Full-Stack Hotel Booking Platform (Web App)**  
**Tech Stack:** React.js · Node.js · Express.js · MongoDB · Stripe · Clerk · Tailwind CSS · Cloudinary · Nodemailer

---

## 🧾 Summary

**QuickStay** is a full-featured hotel booking web application built for seamless travel planning and effortless accommodation management. It provides users with an intuitive interface to discover destinations, check availability, explore visuals of listed properties, and complete bookings securely with integrated payments. Developed using the MERN stack, the platform prioritizes fast performance, modern aesthetics, and a smooth, user-centered experience across devices.

The platform not only serves travelers but also empowers property owners. Any registered user can list their own hotels with complete details—such as amenities, pricing, images, and availability—and become a verified host. Owners can manage their listings, monitor real-time bookings, and view detailed room-wise reservations directly through a dedicated dashboard.

Users receive real-time booking confirmations via email immediately after successful reservations, enhancing trust and ensuring smooth communication throughout the process.


---

## ✅ Key Features

- 🔐 **Clerk Authentication**: Simple, secure sign-up/login with session management.
- 💳 **Stripe Integration**: End-to-end checkout flow with real-time payments.
- 🏨 **Hotel Browsing & Filtering**: Search and filter by location, dates, and guests.
- 🖼️ **Media Uploads**: Cloudinary integration for hotel images and media management.
- 📬 **Automated Emails**: Booking confirmations and user emails powered by Nodemailer.
- 🧩 **Reusable Components**: Clean UI built with PrebuiltUI and styled using Tailwind CSS.
- 📊 **Dashboard Interface**: Dedicated admin/user dashboards for managing listings and bookings.
- 📱 **Fully Responsive**: Mobile-first design that works seamlessly on all screen sizes.

---

## 💡 Tech Highlights

| Layer      | Stack / Tool            |
|------------|--------------------------|
| Frontend   | React.js, Tailwind CSS, PrebuiltUI |
| Backend    | Node.js, Express.js       |
| Database   | MongoDB (via Mongoose)    |
| Auth       | Clerk                     |
| Payments   | Stripe                    |
| Media      | Cloudinary                |
| Emails     | Nodemailer                |

---

## 👨‍💻 Project Created & Maintained By :-

**Sachin Rajguru**  
LinkedIn: https://www.linkedin.com/in/sachin-rajguru-611249296/.  
GitHub: https://github.com/Sachin1829Rajguru.

---
"""
result=RecursiveCharacterTextSplitter.from_language(
language=Language.MARKDOWN,
chunk_size=1100,
chunk_overlap=0
).split_text(text)
print(len(result))
for r in result:
    print(f'"{r}"')