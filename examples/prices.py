def price_after_discount(items, coupon):
    subtotal = 0
    for unit_price, quantity in items:
        subtotal += unit_price * quantity
    if subtotal >= 100:
        subtotal -= coupon
    return max(subtotal, 0)
