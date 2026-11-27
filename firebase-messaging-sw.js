/* عامل الخدمة: هو من يستقبل الإشعار والموقع مغلق.
   يجب أن يبقى في جذر الموقع وبهذا الاسم بالضبط — Firebase يبحث عنه
   هنا ولا يقبله في مجلّد فرعي. */
importScripts('https://www.gstatic.com/firebasejs/10.12.0/firebase-app-compat.js');
importScripts('https://www.gstatic.com/firebasejs/10.12.0/firebase-messaging-compat.js');

firebase.initializeApp({
  apiKey: "AIzaSyDfG990oKmfDIjvgcyRufhNv-VK4DyyG4A",
  authDomain: "krm-stocks.firebaseapp.com",
  projectId: "krm-stocks",
  storageBucket: "krm-stocks.firebasestorage.app",
  messagingSenderId: "317882690506",
  appId: "1:317882690506:web:790be2a4214f8270bcfd33"
});

const messaging = firebase.messaging();

messaging.onBackgroundMessage(function (payload) {
  const n = payload.notification || {};
  const d = payload.data || {};
  self.registration.showNotification(n.title || 'KRM Stocks', {
    body: n.body || '',
    icon: '/krm-stocks/icon-192.png',
    badge: '/krm-stocks/icon-192.png',
    tag: d.tag || n.tag || 'krm',
    dir: 'rtl',
    lang: 'ar',
    data: { url: 'https://krmsell94.github.io/krm-stocks/' }
  });
});

// نقرة على الإشعار تفتح الموقع، أو تُظهر نافذته إن كانت مفتوحة
self.addEventListener('notificationclick', function (event) {
  event.notification.close();
  const url = (event.notification.data && event.notification.data.url)
            || 'https://krmsell94.github.io/krm-stocks/';
  event.waitUntil(
    clients.matchAll({ type: 'window', includeUncontrolled: true }).then(function (list) {
      for (const c of list) {
        if (c.url.indexOf('krm-stocks') !== -1 && 'focus' in c) return c.focus();
      }
      return clients.openWindow ? clients.openWindow(url) : null;
    })
  );
});
