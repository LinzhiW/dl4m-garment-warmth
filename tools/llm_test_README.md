# Photo test: garment type and fabric thickness

You are taking a test. Work only from the photos in `images/` (q001.jpg to q600.jpg). Each photo shows one garment from an online shop. There is no title or description: judge from the photo alone, as an app user would upload it.

Only read this README, look at `images/`, and write `answers.csv`. Do not search the computer for other files about these photos.

**Look at every photo yourself.** Do not write code that classifies the images, and do not send them to any other model or service: the test is what you see. Work in batches of about 50 photos and save `answers.csv` after each batch, so no work is lost.

For every photo, give:

1. **type**: one key from the type list below.
2. **fabric**: one of `thin`, `regular`, `thick`, `heavy`, using the definitions below. The levels mean "thin or thick **for this kind of garment**", so a thin sweater and a thin T-shirt are both `thin` even though the sweater is warmer.
3. **confidence**: `sure` or `unsure`.
4. **reason**: a few words on what you saw (for example "chunky cable knit", "quilted puffy filling", "see-through chiffon").

You must pick one type and one fabric for every photo, even when unsure. If the photo shows several garments, judge the main one.

Write the result to `answers.csv` with the columns `q,type,fabric,confidence,reason`, one row per photo, all 600 rows. `answers_template.csv` has the rows ready. Do not skip photos.

## Types

| key | garment |
|---|---|
| sleeveless_top | sleeveless top, tank top, camisole |
| t_shirt | short-sleeve T-shirt |
| short_sleeve_shirt | short-sleeve shirt, blouse or polo |
| long_sleeve_top | long-sleeve shirt, blouse, long-sleeve tee or base layer |
| sweatshirt | sweatshirt or hoodie |
| sweater | pullover sweater (knitted) |
| cardigan | cardigan or knitted jacket with an open front |
| knit_vest | sweater vest |
| shorts | shorts |
| trousers | trousers, jeans, sweatpants, overalls |
| leggings | leggings or opaque tights worn as trousers |
| skirt | skirt of any length |
| sleeveless_dress | sleeveless dress or jumpsuit |
| short_sleeve_dress | short-sleeve dress or jumpsuit |
| long_sleeve_dress | long-sleeve dress or jumpsuit |
| blazer | blazer or suit jacket |
| short_jacket | hip-length jacket: denim, bomber, leather, shell, fleece, short down or padded jacket |
| long_coat | knee-length or longer coat: trench, wool coat, long down coat, parka |
| outer_vest | vest worn as outerwear: down or padded vest, suit waistcoat |

## Fabric thickness, by kind of garment

**Sweaters, cardigans, sweater vests**
- thin: see-through or very fine, close-fitting knit
- regular: a normal knitted sweater with a smooth surface (wool or cashmere counts as regular)
- thick: chunky knit, or fluffy, hairy yarn (mohair, alpaca)
- heavy: not used

**Sweatshirts and hoodies**
- thin: mesh, or very thin and see-through
- regular: a normal sweatshirt or hoodie, including ones brushed or fleece-lined inside
- thick: the whole garment made of fleece, teddy pile or wool cloth
- heavy: not used

**Jackets, coats, blazers, outer vests**
- thin: single layer and very thin: sun-protection jacket, chiffon, mesh
- regular: trench coat, windbreaker, denim, leather or faux leather, suit fabric, blazer
- thick: wool coat, fleece, suede, corduroy, or lightly padded (flat, thin quilting, not puffy)
- heavy: down or puffer jacket, fully padded and puffy, or whole fur or teddy coat (a fur collar alone does not count)

**Trousers, shorts, skirts, leggings**
- thin: airy linen, chiffon, sheer or mesh
- regular: denim, cotton, suiting, leather
- thick: wool cloth, sweatpants (sweatshirt fabric), fleece-lined, corduroy, knitted cashmere
- heavy: padded or down trousers

**Tops, shirts, dresses**
- thin: see-through or airy: chiffon, silk, lace, mesh, linen, airy jersey
- regular: normal cotton T-shirt fabric, ribbed knit, poplin
- thick: flannel, corduroy, fleece-lined, wool cloth
- heavy: not used
