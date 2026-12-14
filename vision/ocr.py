def read_text(frame):
    import easyocr
    import cv2
    reader = easyocr.Reader(["en"], gpu=False)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = reader.readtext(rgb, detail=0, paragraph=True)
    return [str(item) for item in results if str(item).strip()]
