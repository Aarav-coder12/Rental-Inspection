"""End-to-end smoke tests: python -m unittest discover tests"""
import io
import os
import re
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import create_app


def make_wall(crack=False, stain=False):
    rng = np.random.default_rng(1)
    img = np.full((600, 800, 3), 215, np.uint8)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    if crack:
        pts = np.array([[100, 80], [180, 200], [150, 320], [260, 450], [240, 560]], np.int32)
        cv2.polylines(img, [pts], False, (40, 40, 40), 3)
    if stain:
        cv2.ellipse(img, (580, 260), (110, 80), 0, 0, 360, (150, 160, 165), -1)
        img = cv2.GaussianBlur(img, (5, 5), 0)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


class AppTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.app = create_app({
            "TESTING": True, "DATABASE": os.path.join(self.tmp, "t.db"),
            "UPLOAD_FOLDER": os.path.join(self.tmp, "up"), "REPORT_FOLDER": os.path.join(self.tmp, "rep"),
            "YOLO_WEIGHTS": os.path.join(self.tmp, "none.pt")})
        self.land, self.ten, self.other = (self.app.test_client() for _ in range(3))

    def csrf(self, c, url="/login"):
        html = c.get(url).get_data(as_text=True)
        return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)

    def post(self, c, url, data=None, page="/login", **kw):
        data = dict(data or {})
        data["csrf_token"] = self.csrf(c, page)
        return c.post(url, data=data, **kw)

    def register_login(self, c, name, email, role):
        r = self.post(c, "/register", dict(name=name, email=email, password="Passw0rd1", role=role), "/register")
        self.assertEqual(r.status_code, 302)
        r = self.post(c, "/login", dict(email=email, password="Passw0rd1"))
        self.assertEqual(r.status_code, 302)

    def test_full_flow(self):
        # CSRF enforced
        self.assertEqual(self.land.post("/login", data={}).status_code, 400)
        # validation
        r = self.post(self.land, "/register", dict(name="A", email="bad", password="x", role=""), "/register")
        self.assertEqual(r.status_code, 400)
        self.register_login(self.land, "Lena Landlord", "l@x.com", "landlord")
        self.register_login(self.ten, "Tom Tenant", "t@x.com", "tenant")
        self.register_login(self.other, "Olive Other", "o@x.com", "tenant")
        self.post(self.land, "/properties", dict(name="Flat 1", address="12 Main Street", tenant_email="t@x.com"), "/properties")
        # unauthenticated access redirected
        self.assertEqual(self.app.test_client().get("/dashboard").status_code, 302)
        ids = []
        for crack, stain in [(False, False), (True, True)]:
            r = self.post(self.ten, "/upload", dict(property_id=1, room="Bedroom", notes="Test",
                          image=(io.BytesIO(make_wall(crack, stain)), "wall.png")), "/upload",
                          content_type="multipart/form-data")
            self.assertEqual(r.status_code, 302, r.get_data(as_text=True)[:300])
            ids.append(int(r.headers["Location"].rsplit("/", 1)[1]))
        page = self.ten.get(f"/inspections/{ids[1]}").get_data(as_text=True)
        self.assertIn("No trained damage model installed", page)
        self.assertIn("Possible wall crack", page)
        # bad uploads
        r = self.post(self.ten, "/upload", dict(property_id=1, room="Bedroom", image=(io.BytesIO(b"x"), "a.gif")),
                      "/upload", content_type="multipart/form-data")
        self.assertEqual(r.status_code, 400)
        r = self.post(self.ten, "/upload", dict(property_id=1, room="Bedroom", image=(io.BytesIO(b"notimage"), "a.png")),
                      "/upload", content_type="multipart/form-data")
        self.assertEqual(r.status_code, 400)
        # authorization
        self.assertEqual(self.other.get(f"/inspections/{ids[1]}").status_code, 403)
        # review
        r = self.post(self.ten, "/observations/1/review", dict(status="confirmed"), f"/inspections/{ids[1]}")
        self.assertEqual(r.status_code, 302)
        # compare
        r = self.post(self.land, "/compare", dict(before_id=ids[0], after_id=ids[1]), "/compare")
        self.assertEqual(r.status_code, 302)
        cpage = self.land.get(r.headers["Location"]).get_data(as_text=True)
        self.assertIn("Possible visual changes", cpage)
        # report
        r = self.post(self.land, f"/inspections/{ids[1]}/report", {}, f"/inspections/{ids[1]}")
        self.assertEqual(r.status_code, 302)
        pdf = self.land.get(r.headers["Location"])
        self.assertTrue(pdf.data.startswith(b"%PDF"))
        # chatbot
        for q in ["Which room has the most issues?", "What damage was detected in the bedroom?",
                  "Compare previous and current inspection", "Summary of property condition", "hello"]:
            r = self.land.post("/chat/ask", json={"question": q}, headers={"X-CSRF-Token": self.csrf(self.land, "/chat")})
            self.assertEqual(r.status_code, 200)
            print(q, "->", r.get_json()["answer"][:160])
        for url in ["/dashboard", "/properties", "/reports", "/compare", "/chat", "/upload"]:
            self.assertEqual(self.land.get(url).status_code, 200, url)


if __name__ == "__main__":
    unittest.main()
