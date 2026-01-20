from langchain_text_splitters import RecursiveCharacterTextSplitter
text="""
The Indian Premier League (IPL) is one of the most popular and influential cricket tournaments in the world. Launched in 2008 by the Board of Control for Cricket in India (BCCI), the IPL transformed the way cricket is played, watched, and commercialized. Combining high-quality cricket with entertainment, the league follows a fast-paced Twenty20 (T20) format that appeals to fans of all ages.

The IPL features franchise-based teams representing major Indian cities such as Mumbai, Chennai, Bengaluru, Kolkata, and Delhi. Each team consists of a mix of Indian and international players, selected through a highly competitive auction system. This unique structure allows young domestic players to share the field with some of the greatest cricketers in the world, providing invaluable exposure and learning opportunities.

One of the key reasons behind the IPL’s success is its emphasis on entertainment. Cheerleaders, live music, celebrity team owners, and dramatic on-field moments create a festival-like atmosphere. Matches are usually played in the evening, making them accessible to a large television and online audience. As a result, the IPL consistently records massive viewership both in India and abroad.

Beyond entertainment, the IPL has played a crucial role in the development of Indian cricket. It has helped identify and nurture emerging talents such as Jasprit Bumrah, Hardik Pandya, and Rishabh Pant, many of whom later became key players for the national team. The league has also boosted India’s sports economy by generating employment and attracting global sponsorships.

In conclusion, the IPL is more than just a cricket tournament—it is a cultural phenomenon. By blending sport, business, and entertainment, the IPL has redefined modern cricket and continues to set new standards for professional sports leagues worldwide.
"""
chunks=RecursiveCharacterTextSplitter(chunk_size=10000,chunk_overlap=0).split_text(text)
print(len(chunks))
for chunk in chunks:
    print(f'"{chunk}"')