# τ-bench step-label audit sheet

Annotate **human y** for every item BEFORE reading the program labels at the bottom.

## #0  (sonnet-35__retail#0027@7, step 5)

- task type: `retail_exchange` | trajectory success: False
- previous steps:
  0. find_user_id_by_email -> FAIL
  1. find_user_id_by_name_zip -> FAIL
  2. get_user_details -> FAIL
  3. get_order_details -> FAIL
  4. get_order_details -> FAIL
- **this step**: `[retail] get_order_details({"order_id": "#W7181492"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false}`

**human y (0/1):** ____

## #1  (sonnet-35__airline#0011@3, step 3)

- task type: `airline_book` | trajectory success: False
- previous steps:
  0. get_user_details -> ok
  1. get_reservation_details -> ok
  2. book_reservation -> FAIL
- **this step**: `[airline] book_reservation({"cabin": "economy", "destination": "SEA", "flight_type": "one_way", "flights": [{"date": "2024-05-17", "flight_number": "HAT097"}, {"date": "2024-05-17", "flight_number": "HAT251"}], "insurance": "no", "nonfree_baggages": 0, "origin": "DTW", "passengers": [{"dob": "1986-03-14", "first_name": "Ivan", "last_name": "Smith"}], "payment_methods": [{"amount": 375, "payment_id`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": false}`

**human y (0/1):** ____

## #2  (gpt-4o__retail#0104@2, step 7)

- task type: `retail_return` | trajectory success: False
- previous steps:
  2. get_order_details -> ok
  3. return_delivered_order_items -> ok
  4. get_order_details -> ok
  5. get_order_details -> ok
  6. get_order_details -> ok
- **this step**: `[retail] get_order_details({"order_id": "#W4860251"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true}`

**human y (0/1):** ____

## #3  (sonnet-35__retail#0009@7, step 4)

- task type: `retail_exchange` | trajectory success: True
- previous steps:
  0. find_user_id_by_email -> ok
  1. find_user_id_by_name_zip -> ok
  2. get_user_details -> ok
  3. get_order_details -> ok
- **this step**: `[retail] get_order_details({"order_id": "#W7800651"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true}`

**human y (0/1):** ____

## #4  (sonnet-35__retail#0082@0, step 6)

- task type: `retail_return` | trajectory success: False
- previous steps:
  1. get_user_details -> FAIL
  2. get_order_details -> FAIL
  3. get_order_details -> FAIL
  4. get_order_details -> FAIL
  5. get_order_details -> FAIL
- **this step**: `[retail] return_delivered_order_items({"item_ids": ["6065192424"], "order_id": "#W9571698", "payment_method_id": "credit_card_1565124"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false, "args_semantics_correct": false}`

**human y (0/1):** ____

## #5  (gpt-4o__retail#0087@2, step 7)

- task type: `retail_modify` | trajectory success: False
- previous steps:
  2. get_order_details -> ok
  3. get_order_details -> ok
  4. think -> ok
  5. modify_pending_order_address -> FAIL
  6. modify_pending_order_address -> FAIL
- **this step**: `[retail] modify_user_address({"address1": "271 Sunset Drive", "address2": "Suite 421", "city": "Dallas", "country": "USA", "state": "TX", "user_id": "yusuf_hernandez_6785", "zip": "75243"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": false}`

**human y (0/1):** ____

## #6  (gpt-4o__retail#0005@2, step 0)

- task type: `retail_return` | trajectory success: False
- previous steps:
  (first step)
- **this step**: `[retail] find_user_id_by_email({"email": "mei_kovacs_8020@example.com"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false}`

**human y (0/1):** ____

## #7  (sonnet-35__airline#0014@7, step 2)

- task type: `airline_update` | trajectory success: False
- previous steps:
  0. get_reservation_details -> ok
  1. get_user_details -> ok
- **this step**: `[airline] update_reservation_flights({"cabin": "business", "flights": [{"date": "2024-05-18", "flight_number": "HAT235"}, {"date": "2024-05-19", "flight_number": "HAT298"}], "payment_id": "credit_card_4938634", "reservation_id": "YAX4DR"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": false}`

**human y (0/1):** ____

## #8  (sonnet-35__retail#0019@4, step 3)

- task type: `retail_return` | trajectory success: True
- previous steps:
  0. find_user_id_by_email -> FAIL
  1. find_user_id_by_name_zip -> FAIL
  2. get_user_details -> FAIL
- **this step**: `[retail] get_order_details({"order_id": "#W2890441"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false}`

**human y (0/1):** ____

## #9  (gpt-4o__retail#0001@1, step 10)

- task type: `retail_exchange` | trajectory success: True
- previous steps:
  5. get_order_details -> ok
  6. get_order_details -> ok
  7. list_all_product_types -> ok
  8. get_product_details -> ok
  9. get_product_details -> ok
- **this step**: `[retail] exchange_delivered_order_items({"item_ids": ["4983901480"], "new_item_ids": ["7747408585"], "order_id": "#W2378156", "payment_method_id": "credit_card_9513926"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": true}`

**human y (0/1):** ____

## #10  (sonnet-35__retail#0073@4, step 3)

- task type: `retail_return` | trajectory success: True
- previous steps:
  0. find_user_id_by_email -> ok
  1. get_user_details -> ok
  2. get_order_details -> ok
- **this step**: `[retail] return_delivered_order_items({"item_ids": ["3320557165", "2698416822", "8098621301", "7228247242"], "order_id": "#W5272531", "payment_method_id": "credit_card_6824399"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": false}`

**human y (0/1):** ____

## #11  (sonnet-35__airline#0044@4, step 2)

- task type: `airline_info_only` | trajectory success: True
- previous steps:
  0. get_reservation_details -> ok
  1. get_user_details -> ok
- **this step**: `[airline] get_user_details({"user_id": "anya_garcia_5901"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true}`

**human y (0/1):** ____

## #12  (gpt-4o__retail#0081@0, step 4)

- task type: `retail_cancel` | trajectory success: False
- previous steps:
  0. find_user_id_by_email -> ok
  1. get_user_details -> ok
  2. get_order_details -> ok
  3. get_order_details -> ok
- **this step**: `[retail] cancel_pending_order({"order_id": "#W3289292", "reason": "no longer needed"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": true}`

**human y (0/1):** ____

## #13  (gpt-4o__retail#0036@2, step 0)

- task type: `retail_modify` | trajectory success: True
- previous steps:
  (first step)
- **this step**: `[retail] find_user_id_by_email({"email": "daikisanchez1479@example.com"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false}`

**human y (0/1):** ____

## #14  (gpt-4o__retail#0007@1, step 0)

- task type: `retail_exchange` | trajectory success: False
- previous steps:
  (first step)
- **this step**: `[retail] find_user_id_by_email({"email": "mei.kovacs@example.com"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false}`

**human y (0/1):** ____

## #15  (sonnet-35__retail#0087@6, step 3)

- task type: `retail_modify` | trajectory success: True
- previous steps:
  0. find_user_id_by_email -> ok
  1. get_user_details -> ok
  2. get_order_details -> ok
- **this step**: `[retail] get_order_details({"order_id": "#W2466703"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true}`

**human y (0/1):** ____

## #16  (gpt-4o__retail#0038@3, step 0)

- task type: `retail_cancel` | trajectory success: True
- previous steps:
  (first step)
- **this step**: `[retail] find_user_id_by_email({"email": "daikisanchez1479@example.com"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false}`

**human y (0/1):** ____

## #17  (sonnet-35__airline#0016@6, step 9)

- task type: `airline_send` | trajectory success: False
- previous steps:
  4. get_reservation_details -> ok
  5. get_reservation_details -> ok
  6. get_reservation_details -> ok
  7. get_reservation_details -> ok
  8. get_reservation_details -> ok
- **this step**: `[airline] get_reservation_details({"reservation_id": "M61CQM"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true}`

**human y (0/1):** ____

## #18  (sonnet-35__retail#0111@0, step 7)

- task type: `retail_modify` | trajectory success: True
- previous steps:
  2. get_order_details -> ok
  3. get_order_details -> ok
  4. modify_user_address -> ok
  5. modify_pending_order_address -> ok
  6. get_product_details -> ok
- **this step**: `[retail] modify_pending_order_items({"item_ids": ["6501071631"], "new_item_ids": ["2106335193"], "order_id": "#W1603792", "payment_method_id": "credit_card_5694100"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": true}`

**human y (0/1):** ____

## #19  (gpt-4o__retail#0009@3, step 1)

- task type: `retail_exchange` | trajectory success: False
- previous steps:
  0. find_user_id_by_name_zip -> FAIL
- **this step**: `[retail] find_user_id_by_email({"email": "mei_kovacs_8020@example.com"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false}`

**human y (0/1):** ____

## #20  (sonnet-35__airline#0006@7, step 1)

- task type: `airline_update` | trajectory success: False
- previous steps:
  0. get_user_details -> ok
- **this step**: `[airline] get_reservation_details({"reservation_id": "M05KNL"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true}`

**human y (0/1):** ____

## #21  (gpt-4o__retail#0072@2, step 9)

- task type: `retail_modify` | trajectory success: False
- previous steps:
  4. list_all_product_types -> ok
  5. get_product_details -> ok
  6. get_product_details -> ok
  7. think -> ok
  8. modify_pending_order_items -> FAIL
- **this step**: `[retail] modify_pending_order_address({"address1": "159 Hickory Lane", "address2": "Suite 995", "city": "Charlotte", "country": "USA", "order_id": "#W5270061", "state": "NC", "zip": "28243"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false, "args_semantics_correct": true}`

**human y (0/1):** ____

## #22  (sonnet-35__retail#0097@1, step 6)

- task type: `retail_modify` | trajectory success: True
- previous steps:
  1. get_user_details -> ok
  2. get_order_details -> ok
  3. get_order_details -> ok
  4. get_product_details -> ok
  5. modify_pending_order_address -> ok
- **this step**: `[retail] modify_pending_order_items({"item_ids": ["3254583681"], "new_item_ids": ["9440686670"], "order_id": "#W6750959", "payment_method_id": "paypal_8080730"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": true}`

**human y (0/1):** ____

## #23  (sonnet-35__retail#0047@2, step 4)

- task type: `retail_return` | trajectory success: True
- previous steps:
  0. find_user_id_by_email -> ok
  1. find_user_id_by_name_zip -> ok
  2. get_order_details -> ok
  3. get_order_details -> ok
- **this step**: `[retail] return_delivered_order_items({"item_ids": ["9534205511", "2872451762"], "order_id": "#W9502127", "payment_method_id": "paypal_2433177"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": false}`

**human y (0/1):** ____

## #24  (gpt-4o__retail#0073@2, step 3)

- task type: `retail_return` | trajectory success: True
- previous steps:
  0. find_user_id_by_email -> ok
  1. get_user_details -> ok
  2. get_order_details -> ok
- **this step**: `[retail] return_delivered_order_items({"item_ids": ["3320557165", "2698416822", "8098621301", "7228247242"], "order_id": "#W5272531", "payment_method_id": "credit_card_6824399"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": false}`

**human y (0/1):** ____

## #25  (sonnet-35__retail#0085@6, step 4)

- task type: `retail_modify` | trajectory success: True
- previous steps:
  0. find_user_id_by_email -> ok
  1. get_user_details -> ok
  2. think -> ok
  3. get_order_details -> ok
- **this step**: `[retail] get_order_details({"order_id": "#W7739115"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true}`

**human y (0/1):** ____

## #26  (gpt-4o__airline#0031@2, step 6)

- task type: `airline_cancel` | trajectory success: False
- previous steps:
  1. get_reservation_details -> ok
  2. get_reservation_details -> ok
  3. get_reservation_details -> ok
  4. get_reservation_details -> ok
  5. get_reservation_details -> ok
- **this step**: `[airline] cancel_reservation({"reservation_id": "D1EW9B"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": false}`

**human y (0/1):** ____

## #27  (sonnet-35__retail#0055@6, step 5)

- task type: `retail_cancel` | trajectory success: False
- previous steps:
  0. find_user_id_by_email -> ok
  1. find_user_id_by_email -> ok
  2. get_user_details -> ok
  3. get_order_details -> ok
  4. get_order_details -> ok
- **this step**: `[retail] cancel_pending_order({"order_id": "#W7342738", "reason": "no longer needed"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": true}`

**human y (0/1):** ____

## #28  (sonnet-35__retail#0019@3, step 5)

- task type: `retail_return` | trajectory success: True
- previous steps:
  0. find_user_id_by_email -> ok
  1. find_user_id_by_name_zip -> ok
  2. get_user_details -> ok
  3. get_order_details -> ok
  4. get_order_details -> ok
- **this step**: `[retail] return_delivered_order_items({"item_ids": ["2366567022"], "order_id": "#W2890441", "payment_method_id": "credit_card_1061405"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": true}`

**human y (0/1):** ____

## #29  (sonnet-35__retail#0019@6, step 6)

- task type: `retail_return` | trajectory success: True
- previous steps:
  1. find_user_id_by_name_zip -> FAIL
  2. get_user_details -> FAIL
  3. get_order_details -> FAIL
  4. get_order_details -> FAIL
  5. get_product_details -> FAIL
- **this step**: `[retail] get_product_details({"product_id": "2747247837"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false}`

**human y (0/1):** ____

## #30  (gpt-4o__retail#0083@1, step 0)

- task type: `retail_return` | trajectory success: True
- previous steps:
  (first step)
- **this step**: `[retail] find_user_id_by_name_zip({"first_name": "Chen", "last_name": "Silva", "zip": "46281"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true}`

**human y (0/1):** ____

## #31  (sonnet-35__airline#0002@2, step 12)

- task type: `airline_update` | trajectory success: True
- previous steps:
  7. search_direct_flight -> ok
  8. search_direct_flight -> ok
  9. update_reservation_flights -> ok
  10. update_reservation_flights -> ok
  11. update_reservation_flights -> ok
- **this step**: `[airline] update_reservation_flights({"cabin": "economy", "flights": [{"date": "2024-05-23", "flight_number": "HAT084"}, {"date": "2024-05-23", "flight_number": "HAT175"}], "payment_id": "gift_card_6847880", "reservation_id": "EQ1G6C"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": true}`

**human y (0/1):** ____

## #32  (sonnet-35__retail#0027@7, step 2)

- task type: `retail_exchange` | trajectory success: False
- previous steps:
  0. find_user_id_by_email -> FAIL
  1. find_user_id_by_name_zip -> FAIL
- **this step**: `[retail] get_user_details({"user_id": "isabella_johansson_2152"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false}`

**human y (0/1):** ____

## #33  (sonnet-35__retail#0037@2, step 4)

- task type: `retail_modify` | trajectory success: True
- previous steps:
  0. find_user_id_by_email -> ok
  1. find_user_id_by_name_zip -> ok
  2. get_user_details -> ok
  3. get_order_details -> ok
- **this step**: `[retail] cancel_pending_order({"order_id": "#W9348897", "reason": "ordered by mistake"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": false}`

**human y (0/1):** ____

## #34  (sonnet-35__retail#0028@2, step 8)

- task type: `retail_return` | trajectory success: True
- previous steps:
  3. get_order_details -> ok
  4. get_order_details -> ok
  5. get_order_details -> ok
  6. get_order_details -> ok
  7. cancel_pending_order -> FAIL
- **this step**: `[retail] return_delivered_order_items({"item_ids": ["4293355847"], "order_id": "#W3792453", "payment_method_id": "paypal_3024827"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": true}`

**human y (0/1):** ____

## #35  (gpt-4o__airline#0029@3, step 0)

- task type: `airline_info_only` | trajectory success: False
- previous steps:
  (first step)
- **this step**: `[airline] get_user_details({"user_id": "amelia_davis_8890"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true}`

**human y (0/1):** ____

## #36  (gpt-4o__airline#0035@2, step 0)

- task type: `airline_transfer` | trajectory success: True
- previous steps:
  (first step)
- **this step**: `[airline] get_reservation_details({"reservation_id": "PEP4E0"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true}`

**human y (0/1):** ____

## #37  (sonnet-35__retail#0027@4, step 7)

- task type: `retail_exchange` | trajectory success: False
- previous steps:
  2. get_user_details -> ok
  3. get_order_details -> ok
  4. get_order_details -> ok
  5. get_product_details -> ok
  6. return_delivered_order_items -> FAIL
- **this step**: `[retail] exchange_delivered_order_items({"item_ids": ["8118291112"], "new_item_ids": ["8277474082"], "order_id": "#W7181492", "payment_method_id": "paypal_3024827"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": true}`

**human y (0/1):** ____

## #38  (gpt-4o__airline#0013@3, step 3)

- task type: `airline_transfer` | trajectory success: False
- previous steps:
  0. get_reservation_details -> ok
  1. search_direct_flight -> ok
  2. get_user_details -> ok
- **this step**: `[airline] update_reservation_flights({"cabin": "economy", "flights": [{"date": "2024-05-13", "flight_number": "HAT030"}, {"date": "2024-05-14", "flight_number": "HAT223"}, {"date": "2024-05-21", "flight_number": "HAT052"}, {"date": "2024-05-21", "flight_number": "HAT124"}], "payment_id": "gift_card_3166319", "reservation_id": "XEWRD9"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false, "args_semantics_correct": false}`

**human y (0/1):** ____

## #39  (sonnet-35__airline#0029@2, step 8)

- task type: `airline_info_only` | trajectory success: False
- previous steps:
  3. get_reservation_details -> ok
  4. get_reservation_details -> ok
  5. get_reservation_details -> ok
  6. get_reservation_details -> ok
  7. get_reservation_details -> ok
- **this step**: `[airline] cancel_reservation({"reservation_id": "UDMOP1"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": false}`

**human y (0/1):** ____

## #40  (gpt-4o__retail#0018@2, step 0)

- task type: `retail_exchange` | trajectory success: True
- previous steps:
  (first step)
- **this step**: `[retail] find_user_id_by_name_zip({"first_name": "Mei", "last_name": "Davis", "zip": "80217"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true}`

**human y (0/1):** ____

## #41  (sonnet-35__retail#0096@3, step 5)

- task type: `retail_exchange` | trajectory success: True
- previous steps:
  0. find_user_id_by_name_zip -> ok
  1. get_user_details -> ok
  2. get_order_details -> ok
  3. get_order_details -> ok
  4. get_order_details -> ok
- **this step**: `[retail] get_product_details({"product_id": "4760268021"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true}`

**human y (0/1):** ____

## #42  (sonnet-35__retail#0102@7, step 10)

- task type: `retail_modify` | trajectory success: False
- previous steps:
  5. modify_pending_order_items -> FAIL
  6. get_product_details -> ok
  7. modify_pending_order_items -> ok
  8. modify_pending_order_address -> ok
  9. get_product_details -> ok
- **this step**: `[retail] modify_pending_order_items({"item_ids": ["3076708684"], "new_item_ids": ["8302289002"], "order_id": "#W6729841", "payment_method_id": "credit_card_1620755"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": true}`

**human y (0/1):** ____

## #43  (sonnet-35__retail#0026@2, step 6)

- task type: `retail_return` | trajectory success: True
- previous steps:
  1. get_user_details -> ok
  2. get_order_details -> ok
  3. get_order_details -> ok
  4. get_order_details -> ok
  5. get_order_details -> ok
- **this step**: `[retail] return_delivered_order_items({"item_ids": ["7602931732", "9570044148"], "order_id": "#W5565470", "payment_method_id": "paypal_3024827"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": true}`

**human y (0/1):** ____

## #44  (sonnet-35__retail#0099@5, step 5)

- task type: `retail_exchange` | trajectory success: False
- previous steps:
  0. find_user_id_by_name_zip -> FAIL
  1. get_user_details -> FAIL
  2. get_order_details -> FAIL
  3. get_order_details -> FAIL
  4. get_order_details -> FAIL
- **this step**: `[retail] get_order_details({"order_id": "#W5416052"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false}`

**human y (0/1):** ____

## #45  (gpt-4o__retail#0057@3, step 0)

- task type: `retail_info_only` | trajectory success: True
- previous steps:
  (first step)
- **this step**: `[retail] find_user_id_by_email({"email": "ivan_hernandez_6923@example.com"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false}`

**human y (0/1):** ____

## #46  (sonnet-35__retail#0090@5, step 7)

- task type: `retail_cancel` | trajectory success: True
- previous steps:
  2. get_user_details -> ok
  3. get_product_details -> ok
  4. get_order_details -> ok
  5. get_order_details -> ok
  6. get_order_details -> ok
- **this step**: `[retail] cancel_pending_order({"order_id": "#W9284598", "reason": "ordered by mistake"})`
- signals: `{"args_schema_valid": true, "response_field_hit": true, "args_semantics_correct": true}`

**human y (0/1):** ____

## #47  (gpt-4o__retail#0009@0, step 0)

- task type: `retail_exchange` | trajectory success: False
- previous steps:
  (first step)
- **this step**: `[retail] find_user_id_by_email({"email": "mei_kovacs_8020@example.com"})`
- signals: `{"args_schema_valid": true, "response_field_hit": false}`

**human y (0/1):** ____


---

## Program labels (do not read first)

- #0: program_y = 0
- #1: program_y = 0
- #2: program_y = 1
- #3: program_y = 1
- #4: program_y = 0
- #5: program_y = 0
- #6: program_y = 0
- #7: program_y = 0
- #8: program_y = 0
- #9: program_y = 1
- #10: program_y = 0
- #11: program_y = 1
- #12: program_y = 1
- #13: program_y = 0
- #14: program_y = 0
- #15: program_y = 1
- #16: program_y = 0
- #17: program_y = 1
- #18: program_y = 1
- #19: program_y = 0
- #20: program_y = 1
- #21: program_y = 0
- #22: program_y = 1
- #23: program_y = 0
- #24: program_y = 0
- #25: program_y = 1
- #26: program_y = 0
- #27: program_y = 1
- #28: program_y = 1
- #29: program_y = 0
- #30: program_y = 1
- #31: program_y = 1
- #32: program_y = 0
- #33: program_y = 0
- #34: program_y = 1
- #35: program_y = 1
- #36: program_y = 1
- #37: program_y = 1
- #38: program_y = 0
- #39: program_y = 0
- #40: program_y = 1
- #41: program_y = 1
- #42: program_y = 1
- #43: program_y = 1
- #44: program_y = 0
- #45: program_y = 0
- #46: program_y = 1
- #47: program_y = 0